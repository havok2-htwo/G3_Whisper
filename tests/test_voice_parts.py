"""Who speaks where inside one piece of voice input (``speaker_turns`` in mode ``transcript_embedding``).

No model and no GPU: a piece is a schedule [(start s, end s, voice seed)], and a window's vector mixes the voices it
covers, as a real print does. The logic, the driver and the endpoint are the real ones.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from unittest import mock

import numpy as np
from starlette.datastructures import FormData

from backend import genesis_whisper_server_diarization_engine as engine
from backend import genesis_whisper_server_v2 as v2
from backend import genesis_whisper_server_voice_parts as vp

from tests.test_speaker_turns_api import _ALIGNED, _GERMAN, _CountingLock, _known, _voice
from tests.test_v2_api import _CapturingApp, _payload, _request, _upload

ME, STRANGER, FRIEND, SECOND_STRANGER = 1, 2, 3, 4


class _Piece:
    """One spoken piece: speech mask, windows and the print of the whole, all from its schedule."""

    def __init__(self, schedule, duration_s: float | None = None, noise: float = 0.5) -> None:
        self.schedule = schedule
        self.duration_s = duration_s or max(b for _, b, _ in schedule) + 0.1
        self.noise = noise
        self.audio = np.full(int(self.duration_s * 16000), 0.01, np.float32)
        t = (np.arange(int(np.ceil(self.duration_s / 0.02))) + 0.5) * 0.02
        self.sm = self._speech(t)
        self.asked: list[np.ndarray] = []

    def _speech(self, t: np.ndarray) -> np.ndarray:
        return np.any([(t >= a) & (t < b) for a, b, _ in self.schedule], axis=0)

    def silero(self) -> np.ndarray:
        t = (np.arange(len(self.audio) // 512) + 0.5) * 512 / 16000
        return np.where(self._speech(t), 0.9, 0.05).astype(np.float32)

    def vector_at(self, start_s: float, length_s: float) -> np.ndarray:
        rng = np.random.default_rng(int(round(start_s * 1000)) * 13 + int(length_s * 100))
        v = self.noise * rng.standard_normal(192) / np.sqrt(192)
        for a, b, seed in self.schedule:
            v = v + max(0.0, min(b, start_s + length_s) - max(a, start_s)) / length_s * _voice(seed)
        return (v / np.linalg.norm(v)).astype(np.float32)

    def windows(self, name: str, frames: np.ndarray | None = None):
        length_s, hop_s = vp.PART_WINDOW_SCALES[name]
        starts = np.arange(0, self.duration_s - length_s + 1e-9, hop_s)  # none in a piece shorter than a window
        starts = np.array([s for s in starts if self.sm[int(s / 0.02): int((s + length_s) / 0.02)].mean() >= 0.5])
        if frames is not None and len(starts):
            starts = starts[vp.touching(starts, length_s, frames)]
        vectors = [self.vector_at(s, length_s) for s in starts]
        return starts, starts + length_s, np.stack(vectors) if vectors else np.zeros((0, 192), np.float32)

    def parts(self, *known: tuple[str, int]):
        def listen_closely(frames: np.ndarray):
            self.asked.append(frames)
            return self.windows(vp.FINE, frames)

        whole = self.vector_at(0.0, self.duration_s)
        return vp.voice_parts(self.sm, self.windows(vp.COARSE), listen_closely, whole,
                              [{"id": name, "vector": _voice(seed), "weight": 1.0} for name, seed in known])


def _refs(turns) -> list[str]:
    return [t["speaker_ref"] for t in turns]


class VoicePartsTests(unittest.TestCase):
    def test_one_voice_is_one_turn_and_needs_no_closer_look(self) -> None:
        piece = _Piece([(0.2, 6.0, ME)])
        turns = piece.parts(("me", ME), ("friend", FRIEND))
        self.assertEqual(_refs(turns), ["me"])
        self.assertEqual(piece.asked, [])
        self.assertAlmostEqual(turns[0]["start_ms"], 200, delta=20)
        self.assertAlmostEqual(turns[0]["end_ms"], 6000, delta=20)
        self.assertAlmostEqual(turns[0]["support_s"], 5.8, delta=0.05)
        np.testing.assert_allclose(turns[0]["vector"], piece.vector_at(0.0, piece.duration_s))

    def test_a_piece_of_somebody_else_is_a_new_voice_without_a_closer_look(self) -> None:
        piece = _Piece([(0.2, 5.0, STRANGER)])
        self.assertEqual(_refs(piece.parts(("me", ME))), ["new:1"])
        self.assertEqual(piece.asked, [])

    def test_somebody_talking_in_between_without_a_pause_gets_a_turn_of_their_own(self) -> None:
        piece = _Piece([(0.2, 4.0, ME), (4.0, 5.6, STRANGER), (5.6, 9.0, ME)], noise=0.1)
        turns = piece.parts(("me", ME))
        self.assertEqual(_refs(turns), ["me", "new:1", "me"])
        # A window over the change still sounds like both, so the found part is rather a little short than too long.
        self.assertAlmostEqual(turns[1]["start_ms"], 4000, delta=350)
        self.assertAlmostEqual(turns[1]["end_ms"], 5600, delta=350)
        # the print of a part is clean: no window that reaches into the other voice
        for turn, own, other in ((turns[0], ME, STRANGER), (turns[1], STRANGER, ME), (turns[2], ME, STRANGER)):
            self.assertGreater(float(turn["vector"] @ _voice(own)), 0.97)
            self.assertLess(float(turn["vector"] @ _voice(other)), float(_voice(ME) @ _voice(STRANGER)) + 0.1)
        # turns follow each other without a gap in speech or an overlap
        self.assertLessEqual(turns[0]["end_ms"], turns[1]["start_ms"])
        self.assertLessEqual(turns[1]["end_ms"], turns[2]["start_ms"])

    def test_only_the_place_that_deviates_is_listened_to_closely(self) -> None:
        piece = _Piece([(0.0, 14.0, ME), (14.0, 15.2, STRANGER), (15.2, 30.0, ME)])
        piece.parts(("me", ME))
        self.assertEqual(len(piece.asked), 1)
        frames = np.flatnonzero(piece.asked[0]) * 0.02
        self.assertGreater(frames.min(), 11.0)
        self.assertLess(frames.max(), 18.0)
        self.assertLess(len(piece.windows(vp.FINE, piece.asked[0])[0]), 30)  # of about 118 in the piece

    def test_both_ends_of_a_piece_count(self) -> None:
        self.assertEqual(_refs(_Piece([(0.1, 1.2, STRANGER), (1.2, 6.0, ME)]).parts(("me", ME))), ["new:1", "me"])
        self.assertEqual(_refs(_Piece([(0.1, 5.0, ME), (5.0, 6.1, STRANGER)]).parts(("me", ME))), ["me", "new:1"])

    def test_every_voice_sent_along_can_be_found_again(self) -> None:
        # A profile and a voice only heard in this conversation are the same to the service.
        piece = _Piece([(0.1, 4.0, ME), (4.0, 5.6, FRIEND), (5.6, 8.0, ME), (8.0, 9.6, SECOND_STRANGER)])
        turns = piece.parts(("me", ME), ("friend", FRIEND), ("x7", SECOND_STRANGER))
        self.assertEqual(_refs(turns), ["me", "friend", "me", "x7"])

    def test_a_voice_that_resembles_the_main_voice_is_told_apart_when_we_know_it(self) -> None:
        alike = _voice(ME) + _voice(FRIEND)
        with mock.patch(f"{__name__}._voice", side_effect=lambda seed: alike / np.linalg.norm(alike) if seed == 99 else _REAL_VOICE(seed)):
            piece = _Piece([(0.1, 4.0, ME), (4.0, 6.0, 99), (6.0, 9.0, ME)])
            self.assertEqual(_refs(piece.parts(("me", ME), ("brother", 99))), ["me", "brother", "me"])

    def test_the_main_voice_is_the_one_the_piece_fits_best(self) -> None:
        piece = _Piece([(0.1, 5.0, FRIEND), (5.0, 6.2, ME), (6.2, 9.0, FRIEND)])
        self.assertEqual(_refs(piece.parts(("me", ME), ("friend", FRIEND))), ["friend", "me", "friend"])
        # Somebody else in the friend's piece is found too: it is the friend's voice the piece is measured against.
        piece = _Piece([(0.1, 5.0, FRIEND), (5.0, 6.5, STRANGER), (6.5, 9.0, FRIEND)])
        self.assertEqual(_refs(piece.parts(("me", ME), ("friend", FRIEND))), ["friend", "new:1", "friend"])

    def test_what_the_frames_say_counts_even_if_the_print_of_the_part_sounds_like_the_main_voice(self) -> None:
        piece = _Piece([(0.1, 4.0, ME), (4.0, 5.6, STRANGER), (5.6, 9.0, ME)])
        own = np.ones(len(piece.sm), bool)
        own[350:] = False  # 7 s on: the main voice's own windows
        with mock.patch.object(vp, "split", return_value=own):
            turns = piece.parts(("me", ME))
        self.assertEqual(_refs(turns), ["me", "new:1"])
        self.assertGreater(float(turns[1]["vector"] @ _voice(ME)), 0.7)

    def test_two_new_voices_are_told_apart_and_one_stays_one(self) -> None:
        piece = _Piece([(0.1, 3.0, ME), (3.0, 4.5, STRANGER), (4.5, 7.0, ME), (7.0, 8.5, SECOND_STRANGER),
                        (8.5, 11.0, ME), (11.0, 12.5, STRANGER), (12.5, 15.0, ME)])
        refs = _refs(piece.parts(("me", ME)))
        self.assertEqual(refs, ["me", "new:1", "me", "new:2", "me", "new:1", "me"])

    def test_a_part_too_short_for_a_print_keeps_its_ref_without_a_vector(self) -> None:
        piece = _Piece([(0.1, 4.0, ME), (4.0, 5.2, STRANGER), (5.2, 9.0, ME)])
        real = vp._print_of
        with mock.patch.object(vp, "_print_of", side_effect=lambda w, mask: (None, "") if mask.sum() < 100 else real(w, mask)):
            turns = piece.parts(("me", ME))
        self.assertEqual(_refs(turns), ["me", "new:1", "me"])
        self.assertIsNone(turns[1]["vector"])
        self.assertIsNone(turns[1]["cos"])
        self.assertIsNotNone(turns[0]["vector"])

    def test_a_voice_that_only_sounds_different_for_a_moment_is_not_cut_up(self) -> None:
        # Laughing, whispering: some windows drift off far enough for a closer look, none to somebody else.
        odd = _voice(ME) + 0.95 * _voice(77)
        with mock.patch(f"{__name__}._voice", side_effect=lambda seed: odd if seed == 99 else _REAL_VOICE(seed)):
            piece = _Piece([(0.1, 4.0, ME), (4.0, 7.0, 99), (7.0, 9.0, ME)], noise=0.9)
            turns, whole = piece.parts(("me", ME)), piece.vector_at(0.0, piece.duration_s)
        self.assertEqual(len(piece.asked), 1)
        self.assertEqual(_refs(turns), ["me"])
        np.testing.assert_allclose(turns[0]["vector"], whole)

    def test_a_piece_too_short_for_a_window_goes_by_its_print(self) -> None:
        for seed, ref in ((ME, "me"), (STRANGER, "new:1")):
            piece = _Piece([(0.0, 1.0, seed)], 1.1)
            self.assertEqual(_refs(piece.parts(("me", ME))), [ref])
            self.assertEqual(piece.asked, [])

    def test_without_known_voices_or_speech_there_is_still_one_turn(self) -> None:
        self.assertEqual(_refs(_Piece([(0.2, 5.0, ME)]).parts()), ["new:1"])
        silent = _Piece([(0.2, 5.0, ME)])
        silent.sm = np.zeros_like(silent.sm)
        turns = silent.parts(("me", ME))
        self.assertEqual([(t["speaker_ref"], t["support_s"]) for t in turns], [("me", 0.0)])


_REAL_VOICE = _voice


class VoicePartsDriverTests(unittest.TestCase):
    def _run(self, piece: _Piece, *, silero: bool = True, silero_error: Exception | None = None):
        self.embedded: dict[int, list[float]] = {}
        self.lock = _CountingLock()

        def embed(windows, window_samples):
            self.embedded.setdefault(window_samples, []).extend(w.start_ms / 1000.0 for w in windows)
            return [piece.vector_at(w.start_ms / 1000.0, window_samples / 16000.0) for w in windows]

        async def whole_print():
            return piece.vector_at(0.0, piece.duration_s)

        async def segment(_lock, audio):
            self.segmented = len(audio)
            return {}

        self.segmented = 0
        with (
            mock.patch.object(engine, "_embed_native", side_effect=embed),
            mock.patch.object(engine._wxc, "silero_available_locally", return_value=silero),
            mock.patch.object(engine._wxc, "silero_frame_probs", new=mock.Mock(return_value=piece.silero(), side_effect=silero_error)),
            mock.patch.object(engine, "segment_sliced", side_effect=segment),
            mock.patch.object(engine, "section_speech_mask", side_effect=lambda _seg, n: piece.sm[:n]),
        ):
            return asyncio.run(engine.compute_voice_parts(
                self.lock, piece.audio, [{"id": "me", "vector": _voice(ME), "weight": 1.0}], whole_print))

    def test_coarse_windows_for_every_piece_fine_ones_only_where_needed(self) -> None:
        self.assertEqual(_refs(self._run(_Piece([(0.0, 9.0, ME)]))), ["me"])
        self.assertEqual(sorted(self.embedded), [24000])
        self.assertEqual(self.embedded[24000], [0.75 * i for i in range(11)])
        self.assertEqual(self.lock.acquired, 1)
        mixed = _Piece([(0.0, 14.0, ME), (14.0, 15.2, STRANGER), (15.2, 30.0, ME)])
        turns = self._run(mixed)
        self.assertEqual(_refs(turns), ["me", "new:1", "me"])
        self.assertTrue(all(10.5 < s < 18.5 for s in self.embedded[12000]), self.embedded[12000])
        self.assertEqual(self.lock.acquired, 2)
        self.assertEqual(self.segmented, 0)
        reference = mixed.parts(("me", ME))
        self.assertEqual(_refs(reference), _refs(turns))
        for a, b in zip(reference, turns):
            self.assertAlmostEqual(a["start_ms"], b["start_ms"], delta=40)

    def test_windows_without_speech_are_not_embedded(self) -> None:
        turns = self._run(_Piece([(0.0, 4.0, ME), (10.0, 14.0, ME)]))
        self.assertTrue(all(s <= 3.0 or s >= 9.0 for s in self.embedded[24000]), self.embedded[24000])
        self.assertAlmostEqual(turns[0]["support_s"], 8.0, delta=0.1)
        self.assertAlmostEqual(turns[0]["end_ms"], 14000, delta=40)

    def test_without_silero_the_segmentation_says_where_speech_is(self) -> None:
        piece = _Piece([(0.0, 4.0, ME), (4.0, 5.2, STRANGER), (5.2, 9.0, ME)])
        for options in (dict(silero=False), dict(silero_error=RuntimeError("kaputt"))):
            with self.subTest(**options):
                self.assertEqual(_refs(self._run(piece, **options)), ["me", "new:1", "me"])
                self.assertEqual(self.segmented, len(piece.audio))


_PARTS = [
    {"start_ms": 0, "end_ms": 4000, "text": "", "speaker_ref": "s1", "cos": 0.91, "vector": _voice(1), "support_s": 3.9},
    {"start_ms": 5000, "end_ms": 9000, "text": "", "speaker_ref": "new:1", "cos": 1.0, "vector": None, "support_s": 0.5},
]


class VoicePartsEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = _CapturingApp()
        v2.create_v2_api(self.app)
        self.endpoint = self.app.routes[("POST", "/v2/audio/process")]

    def _call(self, body: dict, *, parts=None, parts_error: Exception | None = None, print_error: Exception | None = None,
              seconds: int = 10, aligned=None, available: bool = True, text: str = "Guten Morgen. Hallo zusammen."):
        upload = _upload()
        raw_request = json.dumps({"schema_version": "2.0", "mode": "transcript_embedding", **body})
        form = FormData([("file", upload), ("request", raw_request)])

        async def compute(_lock, _audio, known, whole_print):
            self.known, self.whole = known, await whole_print()
            if parts_error:
                raise parts_error
            return [dict(t) for t in (_PARTS if parts is None else parts)]

        self.compute = mock.AsyncMock(side_effect=compute)
        self.embed = mock.AsyncMock(return_value=(_voice(5).astype(float).tolist(), 21), side_effect=print_error)
        self.transcribe = mock.AsyncMock(return_value=(text, 30, 1, "asr-model", _GERMAN))
        self.align = mock.AsyncMock(return_value=list(_ALIGNED) if aligned is None else aligned)
        with (
            mock.patch.object(v2, "_parse_multipart_parts", new=mock.AsyncMock(return_value=(form, upload, raw_request))),
            mock.patch.object(v2, "authorize_api_key", return_value=None),
            mock.patch.object(v2, "load_audio_file", return_value=np.full(16000 * seconds, 0.1, np.float32)),
            mock.patch.object(v2, "_record_log"),
            mock.patch.object(v2, "speaker_turns_available", return_value=available),
            mock.patch.object(v2, "_transcribe_audio", new=self.transcribe),
            mock.patch.object(v2, "_generate_embedding", new=self.embed),
            mock.patch.object(v2, "compute_voice_parts", new=self.compute),
            mock.patch.object(v2, "_align_words_sliced", new=self.align),
            mock.patch.object(v2, "mms_available_locally", return_value=True),
        ):
            response = asyncio.run(self.endpoint(_request(self.app)))
        return response.status_code, _payload(response)

    _ASK = {"speaker_turns": {"known_speakers": [_known()]}}

    def test_text_print_and_parts_come_together(self) -> None:
        status, payload = self._call({**self._ASK, "language": "de"})
        self.assertEqual((status, payload["status"]), (200, "completed"), payload)
        result = payload["result"]
        self.assertEqual(result["transcript"], {"text": "Guten Morgen. Hallo zusammen.", "language": "de"})
        self.assertEqual(result["embedding"], {"vector": _voice(5).astype(float).tolist()})
        self.assertEqual([(t["speaker_ref"], t["text"]) for t in result["speaker_turns"]],
                         [("s1", "Guten Morgen."), ("new:1", "Hallo zusammen.")])
        self.assertIsNone(result["speaker_turns"][1]["vector"])
        # the text and the print are made from the whole piece and the language asked for, as without the field
        self.assertEqual(self.transcribe.await_args.args[2], "de")
        for call in (self.transcribe, self.embed, self.compute):
            self.assertEqual(len(call.await_args.args[1]), 160000)
        self.assertEqual(self.known[0]["id"], "s1")
        np.testing.assert_allclose(self.whole, _voice(5), atol=1e-6)
        self.assertEqual(payload["models"]["embedding"]["id"], "ReDimNet2-B6")
        for key in ("transcription", "embedding", "speaker_turns", "alignment"):
            self.assertIn(key, payload["timings_ms"])

    def test_one_voice_carries_the_text_as_it_is_without_an_alignment(self) -> None:
        text = "Punkt 7:  21 %, ok?"
        _, payload = self._call(self._ASK, parts=_PARTS[:1], text=text)
        self.assertEqual([t["text"] for t in payload["result"]["speaker_turns"]], [text])
        self.align.assert_not_awaited()
        self.assertNotIn("alignment", payload["timings_ms"])

    def test_the_repetition_filter_works_on_both_texts(self) -> None:
        with mock.patch.object(v2, "filter_repeated_patterns", side_effect=lambda text: text.replace("ja ja ja", "ja")):
            _, payload = self._call(self._ASK, parts=_PARTS[:1], text="ja ja ja")
        self.assertEqual(payload["result"]["transcript"]["text"], "ja")
        self.assertEqual(payload["result"]["speaker_turns"][0]["text"], "ja")

    def test_without_the_field_the_mode_is_unchanged(self) -> None:
        _, payload = self._call({})
        self.assertEqual(set(payload["result"]), {"transcript", "embedding"})
        self.compute.assert_not_awaited()
        self.align.assert_not_awaited()

    def test_whatever_fails_in_the_parts_leaves_text_and_print(self) -> None:
        cases = (
            (dict(parts_error=RuntimeError("kaputt")), "SPEAKER_TURNS_UNAVAILABLE"),
            (dict(parts_error=ValueError("kaputt")), "SPEAKER_TURNS_UNAVAILABLE"),
            (dict(seconds=61), "SPEAKER_TURNS_AUDIO_TOO_LONG"),
        )
        for options, code in cases:
            with self.subTest(code=code, **{k: str(v) for k, v in options.items()}):
                status, payload = self._call(self._ASK, **options)
                self.assertEqual((status, payload["status"]), (200, "partial"))
                self.assertIsNone(payload["result"]["speaker_turns"])
                self.assertEqual(payload["result"]["embedding"], {"vector": _voice(5).astype(float).tolist()})
                self.assertEqual(payload["result"]["transcript"]["text"], "Guten Morgen. Hallo zusammen.")
                self.assertEqual([w["code"] for w in payload["warnings"]], [code])

    def test_too_little_speech_for_a_print_keeps_the_text_like_without_the_field(self) -> None:
        for body in (self._ASK, {}):
            status, payload = self._call(body, print_error=ValueError("Zu wenig Sprache"))
            self.assertEqual(status, 200)
            self.assertIsNone(payload["result"]["embedding"])
            self.assertIsNone(payload["result"].get("speaker_turns"))
            self.assertEqual([w["code"] for w in payload["warnings"]], ["VOICE_EMBEDDING_UNAVAILABLE"])

    def test_a_missing_voice_model_is_the_same_error_as_without_the_field(self) -> None:
        answers = [self._call(body, print_error=RuntimeError("ReDimNet2-B6 LM konnte nicht geladen werden."))
                   for body in (self._ASK, {})]
        self.assertEqual(*[(status, payload["error"]["code"]) for status, payload in answers])
        self.assertGreaterEqual(answers[0][0], 500)

    def test_words_without_times_leave_the_parts_empty_and_warn(self) -> None:
        _, payload = self._call(self._ASK, aligned=[])
        self.assertEqual([t["text"] for t in payload["result"]["speaker_turns"]], ["", ""])
        self.assertEqual([w["code"] for w in payload["warnings"]], ["SPEAKER_TURNS_WORDS_UNALIGNED"])

    def test_not_offered_is_422(self) -> None:
        status, payload = self._call(self._ASK, available=False)
        self.assertEqual((status, payload["error"]["code"]), (422, "INVALID_REQUEST"))
        self.transcribe.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
