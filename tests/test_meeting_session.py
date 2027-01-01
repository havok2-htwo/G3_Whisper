"""A recording sent piece by piece (request.session) ends with the result of one request over the whole recording.

The real request path runs with small deterministic stand-ins for the models: every answer depends only on the samples
(and text) a model is given, like the real ones. So a remembered result that does not belong to the samples asked for
changes the answer and fails the comparison.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import genesis_whisper_server_diarization_engine as engine
from backend import genesis_whisper_server_gpu as gpu
from backend import genesis_whisper_server_lid as lid
from backend import genesis_whisper_server_local_diarization as ld
from backend import genesis_whisper_server_session as session_memory
from backend import genesis_whisper_server_speaker_matching as speaker_matching
from backend import genesis_whisper_server_v2 as v2
from backend import genesis_whisper_server_vid as vid
from backend import genesis_whisper_server_wxc as wxc

RATE = 16000
TONES = (300.0, 900.0, 2100.0)


def _meeting(schedule, seconds: float, seed: int = 0) -> np.ndarray:
    """(start, end, speaker) spans as tone pairs with syllables, over faint noise."""

    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    out = 0.0005 * rng.normal(size=len(t))
    for start, end, speaker in schedule:
        on = (t >= start) & (t < end)
        tone = TONES[speaker]
        out[on] += 0.1 * (1.0 + 0.8 * np.sin(2 * np.pi * 3.1 * t[on])) * (
            np.sin(2 * np.pi * tone * t[on]) + 0.5 * np.sin(2 * np.pi * (1.5 * tone + 40 * speaker) * t[on]))
    return np.clip(out, -0.99, 0.99).astype(np.float32)


def _file(samples: np.ndarray, format: str = "WAV", subtype: str = "PCM_16", rate: int = RATE) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format=format, subtype=subtype)
    return buffer.getvalue()


def _id(name: str) -> str:
    return name.ljust(32, "-")


def _bands(clip: np.ndarray) -> np.ndarray:
    """Energy around every tone of TONES."""

    spectrum = np.abs(np.fft.rfft(clip * np.hanning(len(clip)))) ** 2
    hertz = np.fft.rfftfreq(len(clip), 1 / RATE)
    return np.array([spectrum[(hertz > tone - 60) & (hertz < tone + 60)].sum() for tone in TONES])


class Models:
    """The stand-ins, counting what each was asked to compute."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.largest: dict[str, int] = {}  # most items one call (one hold of the GPU lock) got
        self.fail_text = 0
        self.fail_align = 0
        self.stand_in: str | None = None  # the model that answers for the one asked for

    def count(self, name: str, amount: float, items: int = 1) -> None:
        self.seconds[name] = self.seconds.get(name, 0.0) + amount
        self.largest[name] = max(self.largest.get(name, 0), items)

    def segmentation(self, indices, audio):
        indices = list(indices)
        data, prob = np.zeros((len(indices), 589, 3), np.float32), np.zeros((len(indices), 589), np.float32)
        for row, index in enumerate(indices):
            chunk = np.zeros(10 * RATE, np.float32)
            piece = audio[index * RATE: index * RATE + 10 * RATE]
            chunk[: len(piece)] = piece
            step = len(chunk) // 589
            order: list[int] = []
            for frame in range(0, 589, 4):
                part = chunk[frame * step: frame * step + 1200]
                if len(part) < 400 or float(np.mean(part ** 2)) < 1e-5:
                    continue
                speaker = int(np.argmax(_bands(part)))
                if speaker not in order:
                    order.append(speaker)
                data[row, frame: frame + 4, order.index(speaker)] = 1.0
        self.count("seg", len(indices), len(indices))
        return data, prob

    def vector(self, clip: np.ndarray) -> np.ndarray:
        level = np.sqrt(_bands(np.asarray(clip, np.float64)) + 1e-9)
        base = np.zeros(192)
        base[:3] = level / np.linalg.norm(level)
        digest = np.frombuffer(hashlib.blake2b(np.ascontiguousarray(clip).tobytes(), digest_size=48).digest(), np.uint8)
        base[3:51] = (digest.astype(float) - 127.5) / 127.5 * 0.05
        return (base / np.linalg.norm(base)).astype(np.float32)

    def windows(self, windows, *, window_samples):
        self.count(f"dia{window_samples}", len(windows), len(windows))
        return [self.vector(vid._fit_window(window.audio, window_samples)) for window in windows]

    def voices(self, windows, **_):
        windows = list(windows)
        self.count("voice", len(windows), len(windows))
        return [vid.EmbeddedVoiceWindow(self.vector(vid._fit_window(w.audio)), w.start_ms, w.end_ms,
                                        w.clean_duration_seconds, w.quality, w.stitched, w.source_spans)
                for w in windows]

    def languages(self, windows):
        out = []
        for window in windows:
            self.count("lid", len(window) / RATE)
            english = int(np.argmax(_bands(np.asarray(window)))) == 2
            out.append(lid.LidResult("en" if english else "de", 0.95, {"en": 0.95 if english else 0.05, "de": 0.05 if english else 0.95}))
        return out

    def measure(self, indices, audio, chunks, texts, allow_download=True):
        out, total = [], len(audio) / RATE
        indices = list(indices)
        for index in indices:
            (a, b), tokens = chunks[index], texts[index].split()
            self.count("align", b - a, len(indices))
            if self.fail_align:
                self.fail_align -= 1
                out.append(wxc.MeasuredWords(tokens, [None] * len(tokens), False))
                continue
            lo, hi = max(0.0, a - wxc.CHUNK_PAD_S), min(total, b + wxc.CHUNK_PAD_S)
            times = []
            for n, token in enumerate(tokens):
                t0 = lo + (hi - lo) * n / len(tokens)
                # The first word sits in the chunk's padding: it belongs to the chunk before when that one touches it.
                span = (t0, t0 + 0.05 if n == 0 else lo + (hi - lo) * (n + 0.9) / len(tokens))
                times.append(None if "7" in token else span)  # some have no time of their own, like numbers
            out.append(wxc.MeasuredWords(tokens, times, True))
        return out

    async def submit_job(self, segments, _token, key):
        self.key = key
        if self.fail_text:
            self.fail_text -= 1
            raise RuntimeError("ASR kurz weg")
        out = []
        for segment in segments:
            self.count("asr", len(segment) / RATE, len(segments))
            words = []
            for at in range(0, len(segment) - 4000, 8000):
                part = segment[at: at + 8000]
                mark = hashlib.blake2b(np.ascontiguousarray(part).tobytes(), digest_size=2).hexdigest()
                explicit = "" if key[3] == "auto" else key[3]
                words.append(f"{'abc'[int(np.argmax(_bands(part)))]}{explicit}{mark}" + ("." if int(mark, 16) % 5 == 0 else ""))
            out.append(types.SimpleNamespace(text=" ".join(words), batch_id="b", model_id=self.stand_in,
                                             language_logits=None))
        return out


class _Silero:
    """Energy of the 32 ms frame, carrying one frame of state per stream like the recurrent model."""

    def __init__(self) -> None:
        self.reset_states()

    def reset_states(self) -> None:
        self.last = None

    def __call__(self, chunk, _rate):
        level = (chunk.pow(2).mean(1) > 1e-5).float()
        last = level if self.last is None else self.last
        self.last = level
        return (0.7 * level + 0.3 * last)[:, None]


SCHEDULE = [(0.4, 9.0, 0), (9.6, 15.0, 1), (15.2, 23.0, 0), (23.6, 41.0, 1), (41.5, 44.0, 0), (47.0, 60.0, 2),
            (60.4, 66.0, 0), (66.2, 75.0, 2), (75.5, 88.0, 1)]


class _Lock(asyncio.Lock):
    """The GPU lock, noting in which class it is asked for."""

    def __init__(self) -> None:
        super().__init__()
        self.classes: set[str] = set()

    async def acquire(self):
        self.classes.add(gpu.current_gpu_class())
        return await super().acquire()


class SessionCase(unittest.TestCase):
    """The real request path with the stand-ins, and a recording of 90 s."""

    def setUp(self) -> None:
        self.models = Models()
        self.history, self.store = mock.Mock(), mock.Mock()
        self.app = FastAPI()
        self.lock = self.app.state.local_gpu_lock = _Lock()
        self.app.state.whisper_batch_manager = self.models
        v2.create_v2_api(self.app)
        self.registry = session_memory.SessionRegistry()
        for patch in (
            mock.patch.object(session_memory, "registry", self.registry),
            mock.patch.object(v2, "authorize_api_key", return_value="key-a"),
            mock.patch.object(v2, "get_auth_store", return_value=self.store),
            mock.patch.object(v2, "_record_log", self.history),
            mock.patch.object(v2, "history_audio_wanted", return_value=False),
            mock.patch.object(v2, "language_detection_applies", return_value=True),
            mock.patch.object(v2, "embed_voice_windows", self.models.voices),
            mock.patch.object(v2, "measure_word_times", self.models.measure),
            mock.patch.object(wxc, "measure_word_times", self.models.measure),
            mock.patch.object(wxc, "_load_silero_model", return_value=_Silero()),
            mock.patch.object(lid, "detect_languages", self.models.languages),
            mock.patch.object(engine, "segment_audio_range_with_overlap", self.models.segmentation),
            mock.patch.object(engine, "embed_diarization_windows", self.models.windows),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        client = TestClient(self.app)
        self.client = client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.audio = np.round(_meeting(SCHEDULE, 90.0) * 32768) / np.float32(32768)

    def post(self, samples: np.ndarray, session: dict | None = None, file: bytes | None = None, **fields):
        request = {"schema_version": "2.0", "mode": "diarization",
                   "diarization": {"known_speakers": [], "speaker_refinement": "conservative"}, **fields}
        if session is not None:
            request["session"] = session
        answer = self.client.post("/v2/audio/process", files={
            "file": ("piece", _file(samples) if file is None else file, "application/octet-stream"),
            "request": (None, json.dumps(request), "application/json"),
        })
        return answer.status_code, answer.json()

    def piece(self, name: str, start: int, end: int, final: bool = False, **kwargs):
        return self.post(self.audio[start:end], {"id": _id(name), "offset_samples": start, "final": final}, **kwargs)

    @staticmethod
    def comparable(result: dict) -> dict:
        result = json.loads(json.dumps(result))
        result.pop("speaker_refinement", None)  # carries its own processing time
        return result

    def on_the_way(self, result: dict) -> dict:
        """What an answer before the last one shows of ``result``: one vector per voice."""

        result = self.comparable(result)
        for speaker in result["unknown_speakers"] + result["unresolved_speakers"]:
            if speaker["embeddings"]:
                speaker.update(embeddings=speaker["embeddings"][:1], embeddings_truncated=True)
        return result

    def whole(self) -> dict:
        status, body = self.post(self.audio)
        self.assertEqual(status, 200, body)
        return self.comparable(body["result"])

    def run_session(self, sizes, name="meeting-one"):
        at, answers = 0, []
        sizes = iter(sizes)
        while at < len(self.audio):
            end = min(len(self.audio), at + next(sizes))
            status, body = self.piece(name, at, end, final=end == len(self.audio))
            self.assertEqual(status, 200, body)
            at = end
            self.assertEqual(body["session"]["samples"], at)
            answers.append(body)
        return answers


class MeetingSessionTests(SessionCase):
    def test_pieces_end_with_the_result_of_one_request(self) -> None:
        expected = self.whole()
        self.assertEqual(expected["speaker_counts"]["detected"], 3)
        self.assertGreater(len(expected["transcript"]["segments"]), 8)
        self.assertGreater(min(len(speaker["embeddings"]) for speaker in expected["unknown_speakers"]), 1)
        rng = np.random.default_rng(3)
        for name, sizes in (
            ("even-pieces", iter(lambda: 7 * RATE + 123, None)),
            ("random-pieces", iter(lambda: int(rng.integers(3000, 20 * RATE)), None)),
        ):
            with self.subTest(pieces=name):
                answers = self.run_session(sizes, name)
                self.assertGreater(len(answers), 4)
                self.assertEqual(self.comparable(answers[-1]["result"]), expected)
        # One entry per recording: the single request and the two sessions.
        self.assertEqual([call.args[-1] for call in self.history.call_args_list], [expected["transcript"]["text"]] * 3)

    def test_the_history_counts_what_all_steps_took(self) -> None:
        answers = self.run_session(iter(lambda: 30 * RATE, None))
        steps = [[answer["timings_ms"].get(name, 0) for name in ("total", "transcription", "embedding")] for answer in answers]
        self.assertEqual(len(steps), 3)
        self.assertEqual(self.history.call_args.args[4:7], tuple(map(sum, zip(*steps))))

    def test_what_grows_with_the_recording_leaves_the_event_loop_alone(self) -> None:
        seen: dict[str, set[int]] = {}

        def watched(name, real):
            def call(*args, **kwargs):
                seen.setdefault(name, set()).add(threading.get_ident())
                return real(*args, **kwargs)
            return call

        with (
            mock.patch.object(v2, "build_language_superchunks", watched("languages", v2.build_language_superchunks)),
            mock.patch.object(v2, "filter_repeated_patterns", watched("repetitions", v2.filter_repeated_patterns)),
            mock.patch.object(v2, "speech_regions_from_probs", watched("regions", v2.speech_regions_from_probs)),
            mock.patch.object(speaker_matching, "_select_representatives",
                              watched("vectors", speaker_matching._select_representatives)),
            mock.patch.object(session_memory.SessionMemo, "key", watched("keys", session_memory.SessionMemo.key)),
            mock.patch.object(v2, "_enter_session", watched("loop", v2._enter_session)),
        ):
            self.run_session(iter(lambda: 45 * RATE, None))
        self.assertEqual(len(seen["loop"]), 1)
        for name in ("languages", "repetitions", "regions", "vectors"):
            self.assertFalse(seen[name] & seen["loop"], name)
        self.assertGreater(len(seen["keys"]), 1)  # those of the voice windows, which hash the stitched ones

    def test_another_segmentation_checkpoint_starts_over(self) -> None:
        self.piece("new-checkpoint", 0, 60 * RATE)
        self.models.seconds.clear()
        with mock.patch.dict(engine.current_settings, {"segmentation_model_path": "another.bin"}):
            self.piece("new-checkpoint", 60 * RATE, len(self.audio), final=True)
        self.assertEqual(self.models.seconds["seg"], 81)  # every 10 s chunk of the 90 s, not only the new ones

    def test_every_step_equals_one_request_over_the_same_audio(self) -> None:
        at, step = 0, 19 * RATE + 7
        while at < len(self.audio):
            _, body = self.piece("every-step", at, at + step)
            at = min(len(self.audio), at + step)
            _, once = self.post(self.audio[:at])
            self.assertEqual(self.comparable(body["result"]), self.on_the_way(once["result"]), at)

    def test_another_language_on_the_way_decodes_everything_again(self) -> None:
        _, once = self.post(self.audio, language="en")
        self.assertNotEqual(self.comparable(once["result"]), self.whole())
        self.piece("new-language", 0, 50 * RATE)
        _, body = self.piece("new-language", 50 * RATE, len(self.audio), final=True, language="en")
        self.assertEqual(self.comparable(body["result"]), self.comparable(once["result"]))

    def test_known_audio_is_not_computed_again(self) -> None:
        self.whole()
        once = dict(self.models.seconds)
        self.models.seconds.clear()
        self.run_session(iter(lambda: 10 * RATE, None))
        pieces = self.models.seconds
        for name in ("dia48000", "dia24000"):
            self.assertEqual(pieces[name], once[name], name)
        # Every chunk once, plus per step the chunk that is not full yet.
        self.assertLessEqual(pieces["seg"], once["seg"] + 9)
        # The open chunk is decoded again while it grows, everything before it never.
        self.assertLess(pieces["asr"], 3.2 * once["asr"])

    def test_a_session_holds_the_gpu_for_short_slices_in_the_class_of_its_pace(self) -> None:
        self.whole()
        file = dict(self.models.largest)
        self.assertEqual(self.lock.classes, {gpu.BACKGROUND})
        self.models.largest.clear()
        self.lock.classes.clear()
        self.run_session(iter(lambda: 45 * RATE, None))  # the 90 s a recording may be ahead of the clock
        self.assertEqual(self.lock.classes, {gpu.LIVE})
        for name, most in (("seg", 32), ("voice", 16), ("align", 1), ("dia48000", vid.diarization_batch_windows(48000)),
                           ("dia24000", vid.diarization_batch_windows(24000))):
            self.assertLessEqual(self.models.largest[name], most, name)
            self.assertGreaterEqual(file[name], self.models.largest[name], name)
        self.assertGreater(file["voice"], 16)
        self.lock.classes.clear()
        self.post(np.tile(self.audio, 2), {"id": _id("a-backlog"), "offset_samples": 0, "final": False})
        self.assertEqual(self.lock.classes, {gpu.BACKGROUND})

    def growing(self, compute):
        """(seconds, what ``compute(audio)`` gives with the memory of the pieces so far, what it gives without)."""

        async def remembered(memo):
            token = session_memory.bind(memo)
            try:
                return await compute(memo.audio())
            finally:
                session_memory.unbind(token)

        memo, at = session_memory.SessionMemo(), 0
        for end in (int(4.3 * RATE), int(12.7 * RATE), int(15.2 * RATE), 31 * RATE, int(44.9 * RATE)):
            memo.append(self.audio[at:end])
            at = end
            yield end / RATE, asyncio.run(remembered(memo)), asyncio.run(compute(self.audio[:end]))

    def test_remembered_chunks_equal_a_fresh_segmentation(self) -> None:
        """Ten chunks overlap, so one wrong one (the padded tail kept although it has grown) hides in the sentences."""

        async def segment(audio):
            return await engine.segment_sliced(asyncio.Lock(), audio, overlap=True)

        for end, kept, fresh in self.growing(segment):
            for name in ("data", "overlap_prob"):
                np.testing.assert_array_equal(kept[name], fresh[name], f"{name} bis {end} s")

    def test_remembered_windows_equal_fresh_ones(self) -> None:
        async def embed(audio):
            speech = np.arange(len(audio) // 512) // 40 % 3 > 0  # some windows are left out
            starts = ld.plan_scale_starts(len(audio), speech, 512)
            return await engine.embed_diarization_scales(asyncio.Lock(), audio, starts, ld.BATCH_WINDOW_SCALES)

        for end, kept, fresh in self.growing(embed):
            self.assertEqual(kept.keys(), fresh.keys())
            for name in fresh:
                np.testing.assert_array_equal(kept[name], fresh[name], f"{name} bis {end} s")
        self.assertGreater(len(fresh["s3.0"]), 40)

    def test_a_running_meeting_is_sorted_in_full_now_and_then_and_at_the_end(self) -> None:
        expected, full, tail = self.whole(), [], []
        once = self.models.seconds["lid"]
        self.models.seconds.clear()

        def counted(log, real):
            return lambda features, *args, **kwargs: log.append(features.duration_s) or real(features, *args, **kwargs)

        with mock.patch.object(session_memory, "FULL_SORT_UNTIL_S", 20.0), \
                mock.patch.object(session_memory, "FULL_SORT_EVERY_S", 40.0), \
                mock.patch.object(session_memory, "FULL_SORT_SHARE", 0.0), \
                mock.patch.dict(ld.DEFAULT_PARAMS, tail_s=30.0), \
                mock.patch.object(engine, "diarize_features", counted(full, ld.diarize_features)), \
                mock.patch.object(engine, "diarize_tail", counted(tail, ld.diarize_tail)):
            answers = self.run_session(iter(lambda: 8 * RATE, None))
        self.assertEqual([round(at) for at in full], [8, 16, 56, 90])
        self.assertEqual([round(at) for at in tail], [24, 32, 40, 48, 64, 72, 80, 88])
        self.assertEqual(self.comparable(answers[-1]["result"]), expected)
        # What the view showed on the way: every voice as the schedule has it, away from the borders of the turns.
        for answer in answers:
            names = {}
            for start, end, speaker in SCHEDULE:
                middle = (start + end) * 500
                for span in answer["result"]["transcript"]["segments"]:
                    if span["start_ms"] <= middle < span["end_ms"]:
                        self.assertEqual(names.setdefault(speaker, span["speaker_id"]), span["speaker_id"])
            self.assertEqual(len(set(names.values())), len(names))
        # Between two full sorts only a voice is detected that too little is known of.
        light = {round(a["session"]["samples"] / RATE): a["session"]["computed"].get("lid", 0)
                 for a in answers if a["session"]["light"]}
        self.assertEqual(sorted(light), [round(at) for at in tail])
        self.assertLessEqual(len([at for at, n in light.items() if n]), 2, light)
        self.assertLess(self.models.seconds["lid"], 2.5 * once)
        languages = {s["speaker_id"]: s["language"] for s in answers[-2]["result"]["transcript"]["segments"]}
        self.assertEqual(sorted(languages.values()), ["de", "de", "en"])

    def test_a_light_step_detects_a_new_voice_at_once(self) -> None:
        with mock.patch.object(session_memory, "FULL_SORT_UNTIL_S", 20.0), \
                mock.patch.object(session_memory, "FULL_SORT_EVERY_S", 1000.0), \
                mock.patch.dict(ld.DEFAULT_PARAMS, tail_s=30.0):
            answers = self.run_session(iter(lambda: 15 * RATE, None))
        self.assertEqual([a["session"]["light"] for a in answers], [False, True, True, True, True, False])
        newest = [s for s in answers[3]["result"]["transcript"]["segments"] if s["start_ms"] > 48000][0]
        self.assertEqual(newest["language"], "en")

    def test_how_many_speak_counts_only_at_the_end(self) -> None:
        """A known voice that has not spoken yet, or the number of all, must not split the voices heard so far."""

        voice = self.post(self.audio[: 20 * RATE])[1]["result"]["unknown_speakers"][0]["embeddings"][0]["vector"]
        others = np.random.default_rng(9).standard_normal((3, len(voice)))
        profiles = [{"id": "chair", "embeddings": [voice]}]
        profiles += [{"id": f"silent-{n}", "embeddings": [list(map(float, other))]} for n, other in enumerate(others)]
        for name, wanted, asked in (("known-voices", {"known_speakers": profiles}, {"min_speakers": 4}),
                                    ("number-wanted", {"expected_speakers": 4}, {"num_speakers": 4})):
            fields, full = {"diarization": {"known_speakers": [], "speaker_refinement": "conservative", **wanted}}, []

            def sorted_in_full(features, **kwargs):
                full.append({key: value for key, value in kwargs.items() if value is not None and key.endswith("speakers")})
                return ld.diarize_features(features, **kwargs)

            with self.subTest(name), mock.patch.object(session_memory, "FULL_SORT_UNTIL_S", 20.0), \
                    mock.patch.dict(ld.DEFAULT_PARAMS, tail_s=30.0), \
                    mock.patch.object(engine, "diarize_features", sorted_in_full):
                answers = [self.piece(name, at * RATE, (at + 15) * RATE, final=at == 75, **fields)[1] for at in range(0, 90, 15)]
                # In full again after a minute, and at the end.
                self.assertEqual([a["session"]["light"] for a in answers], [False, True, True, True, False, False])
                self.assertEqual([a["result"]["speaker_counts"]["detected"] for a in answers[:-1]], [2, 2, 2, 3, 3])
                self.assertEqual(full, [{}, {}, asked])
                once = self.post(self.audio, **fields)[1]["result"]
                self.assertEqual(self.comparable(answers[-1]["result"]), self.comparable(once))
                if name == "known-voices":
                    self.assertEqual({a["result"]["speaker_assignments"][0]["speaker_id"] for a in answers}, {"chair"})

    def test_how_often_a_long_recording_is_sorted_in_full(self) -> None:
        sort = session_memory.SortState()
        self.assertFalse(sort.tail_is_enough(600.0, False))  # nothing to go on from
        sort.result, sort.full_at_s, sort.full_cost_s = types.SimpleNamespace(centroids=np.ones((2, 192))), 600.0, 1.0
        self.assertTrue(sort.tail_is_enough(659.0, False))
        self.assertFalse(sort.tail_is_enough(660.0, False))
        self.assertFalse(sort.tail_is_enough(610.0, True))  # the last answer is always sorted in full
        self.assertFalse(sort.tail_is_enough(119.0, False))
        sort.full_cost_s = 15.0  # an hour: a full sort keeps a core busy for 15 s, so every five minutes
        self.assertTrue(sort.tail_is_enough(899.0, False))
        self.assertFalse(sort.tail_is_enough(900.0, False))


class VoiceLanguageTests(unittest.TestCase):
    """The language of a voice between two full sorts hangs on the audio of its turns: every sort numbers the voices
    anew, so the same number can be somebody else."""

    LEVELS = {"de": 0.1, "en": 0.2, "fr": 0.3}  # the stand-in tells the languages by the level

    def setUp(self) -> None:
        self.memo = session_memory.SessionMemo()
        for language in ("de", "en", "fr"):
            self.memo.append(np.full(20 * RATE, self.LEVELS[language], np.float32))
        self.asked: list[float] = []

    def languages(self, light: bool, *turns: tuple[float, float, str]) -> dict[str, str]:
        def detect(windows):
            self.asked += [len(window) / RATE for window in windows]
            names = [min(self.LEVELS, key=lambda name: abs(self.LEVELS[name] - float(window.mean()))) for window in windows]
            return [lid.LidResult(name, 0.95, {name: 0.95}) for name in names]

        rows = [{"start_ms": round(a * 1000), "end_ms": round(b * 1000), "speaker_id": name} for a, b, name in turns]
        request = types.SimpleNamespace(app=types.SimpleNamespace(state=types.SimpleNamespace(local_gpu_lock=asyncio.Lock())))
        self.asked.clear()
        self.memo.begin_step(False)
        self.memo.light = light
        token = session_memory.bind(self.memo)
        try:
            with mock.patch.object(lid, "detect_languages", detect):
                found, decision = asyncio.run(v2._detect_speaker_languages(request, self.memo.audio(), {}, rows, rows))
        finally:
            session_memory.unbind(token)
        self.memo.end_step()
        self.assertEqual(decision.source, "detected")
        return found.by_speaker

    def test_a_voice_keeps_its_language_when_the_numbers_change(self) -> None:
        self.assertEqual(self.languages(False, (0, 20, "A"), (20, 40, "B")), {"A": "de", "B": "en"})
        self.assertEqual(self.languages(True, (0, 20, "B"), (20, 40, "A")), {"B": "de", "A": "en"})
        self.assertEqual(self.asked, [])

    def test_a_new_voice_is_detected_once(self) -> None:
        self.languages(False, (0, 20, "A"), (20, 40, "B"))
        self.assertEqual(self.languages(True, (0, 20, "C"), (20, 40, "B"), (40, 50, "A")), {"A": "fr", "B": "en", "C": "de"})
        self.assertEqual(sum(self.asked), 20)  # ten seconds of the voice, and its turn for the next time
        self.assertEqual(self.languages(True, (0, 20, "A"), (20, 40, "B"), (40, 50, "C"), (50, 60, "C")),
                         {"A": "de", "B": "en", "C": "fr"})
        self.assertEqual(self.asked, [])

    def test_too_little_known_of_a_voice_is_not_enough(self) -> None:
        self.languages(False, (0, 20, "A"), (20, 23, "B"))
        self.assertEqual(self.languages(True, (0, 20, "A"), (20, 23, "B"), (40, 60, "B")), {"A": "de", "B": "fr"})
        self.assertEqual(sorted(self.asked), [10, 20])


class LostAnswerTests(SessionCase):
    """What a client may do after an answer it did not get, and what it pays for."""

    def test_a_repeated_piece_is_added_once_and_billed_once(self) -> None:
        expected, half = self.whole(), 40 * RATE
        self.store.reset_mock()
        self.piece("lost-answer", 0, half)
        _, again = self.piece("lost-answer", 0, half)
        self.assertEqual(again["session"]["new_ms"], 0)
        _, body = self.piece("lost-answer", half - 5000, len(self.audio), final=True)
        self.assertEqual(self.comparable(body["result"]), expected)
        self.assertEqual(body["session"]["new_ms"], 50000)
        self.assertEqual([call.args for call in self.store.record_api_key_usage.call_args_list],
                         [("key-a", 40.0), ("key-a", 0.0), ("key-a", 50.0)])

    def test_the_last_answer_can_be_asked_for_again(self) -> None:
        answers = self.run_session(iter(lambda: 30 * RATE, None))
        self.models.seconds.clear()
        _, body = self.piece("meeting-one", len(self.audio) - RATE, len(self.audio), final=True)
        self.assertEqual(self.comparable(body["result"]), self.comparable(answers[-1]["result"]))
        self.assertEqual(set(self.models.seconds) - {"seg"}, set())  # only the chunk that is not full runs again
        self.assertEqual(self.history.call_count, 1)

    def test_a_gap_and_an_unknown_session_say_where_to_go_on(self) -> None:
        status, body = self.piece("unknown-session", 5, RATE)
        self.assertEqual((status, body["error"]["code"], body["error"]["details"], body["error"]["retryable"]),
                         (409, "SESSION_GAP", {"samples": 0}, False))
        self.assertEqual(len(self.registry), 0)
        self.piece("with-a-gap", 0, 12 * RATE)
        status, body = self.piece("with-a-gap", 13 * RATE, 14 * RATE)
        self.assertEqual((status, body["error"]["details"]), (409, {"samples": 12 * RATE}))
        _, body = self.piece("with-a-gap", 12 * RATE, len(self.audio), final=True)
        self.assertEqual(self.comparable(body["result"]), self.whole())

    def test_a_recording_may_end_exactly_where_the_last_piece_ended(self) -> None:
        expected, nothing = self.whole(), _file(self.audio[:0])
        self.history.reset_mock()
        self.piece("nothing-new", 0, len(self.audio))
        status, body = self.piece("nothing-new", len(self.audio), len(self.audio), final=True, file=nothing)
        self.assertEqual(status, 200, body)
        self.assertEqual((self.comparable(body["result"]), body["session"]["new_ms"]), (expected, 0))
        self.assertEqual(self.history.call_count, 1)
        status, body = self.piece("nothing-at-all", 0, 0, final=True, file=nothing)
        self.assertEqual((status, body["error"]["code"]), (400, "AUDIO_DECODE_FAILED"))
        self.assertEqual(len(self.registry), 1)

    def test_the_final_piece_gets_in_when_the_memory_is_full(self) -> None:
        self.piece("full-memory", 0, 60 * RATE)
        with mock.patch.object(session_memory, "MAX_TOTAL_BYTES", self.registry.size_bytes() - 1):
            status, body = self.piece("full-memory", 60 * RATE, 75 * RATE)
            self.assertEqual((status, body["error"]["code"], body["error"]["retryable"]), (503, "SESSION_LIMIT", True))
            status, body = self.piece("full-memory", 60 * RATE, len(self.audio), final=True)
        self.assertEqual(status, 200, body)
        self.assertEqual(self.comparable(body["result"]), self.whole())

    def test_a_piece_that_does_not_fit_goes_on_behind_what_is_known(self) -> None:
        self.piece("other-noise", 0, 40 * RATE)
        other = np.random.default_rng(5).normal(0, 0.05, 12 * RATE).astype(np.float32)
        status, body = self.post(other, {"id": _id("other-noise"), "offset_samples": 30 * RATE, "final": False})
        self.assertEqual((status, body["error"]["details"]), (409, {"samples": 40 * RATE}))
        status, body = self.piece("other-noise", 40 * RATE, len(self.audio), final=True)
        self.assertEqual(self.comparable(body["result"]), self.whole())

    def test_an_id_used_again_is_a_new_recording(self) -> None:
        self.piece("one-name", 0, 30 * RATE)
        other = self.audio[::-1][: 20 * RATE].copy()
        status, body = self.post(other, {"id": _id("one-name"), "offset_samples": 0, "final": True})
        self.assertEqual((status, body["session"]["samples"]), (200, 20 * RATE), body)
        _, once = self.post(other)
        self.assertEqual(self.comparable(body["result"]), self.comparable(once["result"]))

    def test_a_failed_step_keeps_the_audio_and_the_next_one_recovers(self) -> None:
        expected, half = self.whole(), 50 * RATE
        self.store.reset_mock()
        self.models.fail_text = 2  # the ASR call and its per-turn fallback
        status, _ = self.piece("broken-step", 0, half)
        self.assertNotEqual(status, 200)
        self.models.fail_text = 0
        status, body = self.piece("broken-step", half, len(self.audio), final=True)
        self.assertEqual(status, 200, body)
        self.assertEqual(self.comparable(body["result"]), expected)
        self.store.record_api_key_usage.assert_called_once_with("key-a", 90.0)

    def test_a_failed_alignment_is_tried_again(self) -> None:
        expected = self.whole()
        self.models.fail_align = 1
        _, body = self.piece("broken-times", 0, 50 * RATE)
        self.assertGreater(body["result"]["transcript"]["diagnostics"]["words_estimated"]
                           if "diagnostics" in body["result"]["transcript"] else 1, 0)
        _, body = self.piece("broken-times", 50 * RATE, len(self.audio), final=True)
        self.assertEqual(self.comparable(body["result"]), expected)

    def test_the_text_of_a_model_that_stood_in_is_not_kept(self) -> None:
        self.whole()
        self.models.stand_in = "another/model"
        self.piece("stand-in", 0, 60 * RATE)
        self.models.stand_in = None
        self.models.seconds.clear()
        self.piece("stand-in", 60 * RATE, len(self.audio), final=True)
        self.assertGreater(self.models.seconds["asr"], 75)
        self.models.stand_in = self.models.key[0]  # the model that was asked for names itself as well
        self.piece("own-name", 0, 60 * RATE)
        self.models.seconds.clear()
        self.piece("own-name", 60 * RATE, len(self.audio), final=True)
        self.assertLess(self.models.seconds["asr"], 75)

    def test_sessions_of_two_keys_never_meet(self) -> None:
        self.piece("same-name", 0, 12 * RATE)
        with mock.patch.object(v2, "authorize_api_key", return_value="key-b"):
            status, _ = self.piece("same-name", 12 * RATE, 14 * RATE)
        self.assertEqual(status, 409)

    def test_requests_without_a_session_remember_nothing(self) -> None:
        self.whole()
        first = dict(self.models.seconds)
        self.models.seconds.clear()
        self.whole()
        self.assertEqual(self.models.seconds, first)
        self.assertIsNone(session_memory.current())


class PieceFormatTests(SessionCase):
    def test_opus_pieces_keep_their_length_and_may_overlap(self) -> None:
        def opus(start, end):
            return _file(self.audio[start:end], "OGG", "OPUS")

        half = 45 * RATE + 77
        for start, end, final in ((0, half, False), (half - 3 * RATE, len(self.audio), True)):
            status, body = self.piece("opus", start, end, final, file=opus(start, end))
            self.assertEqual((status, body.get("session", {}).get("samples")), (200, end), body)
        self.assertEqual(body["result"]["speaker_counts"]["detected"], 3)

    def test_a_piece_that_would_be_resampled_is_refused(self) -> None:
        sound = self.audio[: 4 * RATE]
        for name, file in (("44.1 kHz", _file(sound, rate=44100)), ("no audio", b"not a sound file"),
                           ("MP3", _file(sound, "MP3", "MPEG_LAYER_III")), ("Vorbis", _file(sound, "OGG", "VORBIS"))):
            with self.subTest(file=name):
                status, body = self.piece("wrong-rate", 0, 0, file=file)
                self.assertEqual((status, body["error"]["code"], body["error"]["details"]["field"]),
                                 (422, "INVALID_REQUEST", "file"))
        self.assertEqual(len(self.registry), 0)

    def test_a_piece_never_touches_the_disk(self) -> None:
        minute = self.audio[: 60 * RATE]
        self.assertGreater(len(_file(minute)), 1024 * 1024)  # from here on Starlette alone would write a file
        with mock.patch.object(tempfile.SpooledTemporaryFile, "rollover", side_effect=AssertionError("a file was written")):
            for file in (_file(minute), _file(minute, "FLAC"), _file(minute, "OGG", "OPUS")):
                self.assertEqual(self.post(minute, {"id": _id(f"in-memory-{len(file)}")}, file=file)[0], 200)

    def test_a_recording_has_a_greatest_length(self) -> None:
        with mock.patch.object(session_memory, "MAX_SESSION_SECONDS", 20):
            self.assertEqual(self.piece("long", 0, 20 * RATE)[0], 200)
            status, body = self.piece("long", 20 * RATE, 21 * RATE)
        self.assertEqual((status, body["error"]["code"]), (413, "SESSION_TOO_LONG"))

    def test_the_session_field_is_checked(self) -> None:
        good = _id("good-name")
        self.assertEqual(v2._parse_session({"id": good}, "diarization"), {"id": good, "offset_samples": 0, "final": False})
        for value, mode in (("x", "diarization"), ({"id": "a" * 31}, "diarization"), ({"id": "a" * 65}, "diarization"),
                            ({"id": good, "final": 1}, "diarization"), ({"id": good, "offset_samples": -1}, "diarization"),
                            ({"id": good, "offset_samples": True}, "diarization"), ({"id": good, "more": 1}, "diarization"),
                            ({"id": good}, "transcript")):
            with self.subTest(value=value, mode=mode), self.assertRaises(v2.V2ApiError) as raised:
                v2._parse_request_json(json.dumps({"schema_version": "2.0", "mode": mode, "session": value}))
            self.assertEqual(raised.exception.status_code, 422)


class RegistryTests(unittest.IsolatedAsyncioTestCase):
    """Which recordings stay in memory."""

    def setUp(self) -> None:
        self.registry = session_memory.SessionRegistry()
        self.now = 1000.0
        clock = mock.patch.object(session_memory, "time", types.SimpleNamespace(monotonic=lambda: self.now))
        clock.start()
        self.addCleanup(clock.stop)
        self.sound = np.random.default_rng(1).normal(size=10 * RATE).astype(np.float32) * 0.1

    async def add(self, name: str, start: int = 0, end: int = RATE, finished: bool = False):
        session = await self.registry.enter(name, None, start, self.sound[start:end])
        session.finished = finished
        self.registry.leave(session)
        return session

    async def test_silent_and_finished_recordings_leave_on_time(self) -> None:
        await self.add("running")
        await self.add("finished", finished=True)
        busy = await self.registry.enter("busy", None, 0, self.sound[:RATE])
        self.now += session_memory.FINAL_KEEP_SECONDS + 1
        self.registry.expire()
        self.assertEqual(len(self.registry), 2)
        await self.add("running", RATE, 2 * RATE)  # goes on: its time starts anew
        self.now += session_memory.SESSION_IDLE_SECONDS - 1
        self.registry.expire()
        self.assertEqual(len(self.registry), 2)
        self.now += 2
        self.registry.expire()
        self.assertEqual(len(self.registry), 1)  # a request still works on it
        self.registry.leave(busy)
        self.now += session_memory.SESSION_IDLE_SECONDS + 1
        self.registry.expire()
        self.assertEqual(len(self.registry), 0)

    async def test_they_leave_without_another_request(self) -> None:
        with mock.patch.object(session_memory, "EXPIRE_EVERY_SECONDS", 0.01):
            await self.add("finished", finished=True)
            await asyncio.sleep(0.05)
            self.assertEqual(len(self.registry), 1)
            self.now += session_memory.FINAL_KEEP_SECONDS + 1
            await asyncio.sleep(0.05)
            self.assertEqual(len(self.registry), 0)
            self.assertIsNone(self.registry._timer)
            await self.add("next")  # and the clock starts again
            self.now += session_memory.SESSION_IDLE_SECONDS + 1
            await asyncio.sleep(0.05)
        self.assertEqual(len(self.registry), 0)

    async def test_a_running_recording_never_makes_room_for_another(self) -> None:
        with mock.patch.object(session_memory, "MAX_SESSIONS", 2):
            await self.add("first")
            self.now += 10
            await self.add("second")
            with self.assertRaises(session_memory.SessionLimit):
                await self.add("third")
            await self.add("second", RATE, 2 * RATE, finished=True)
            await self.add("third")
            self.assertEqual({key[1] for key in self.registry._sessions}, {"first", "third"})
            self.now += session_memory.EVICT_IDLE_SECONDS - 5
            await self.add("fourth")  # only the first one has been silent for that long
            self.assertEqual({key[1] for key in self.registry._sessions}, {"third", "fourth"})

    async def test_the_memory_is_limited_for_new_and_for_running_recordings(self) -> None:
        room = session_memory.SessionMemo().size_bytes() + 3 * RATE * 4
        with mock.patch.object(session_memory, "MAX_TOTAL_BYTES", room):
            await self.add("first", 0, 2 * RATE)
            with self.assertRaises(session_memory.SessionLimit):
                await self.add("second", 0, 2 * RATE)
            self.assertEqual(len(self.registry), 1)
            await self.add("first", 2 * RATE, 3 * RATE)
            with self.assertRaises(session_memory.SessionLimit):
                await self.add("first", 3 * RATE, 4 * RATE)
            session = await self.add("first", 2 * RATE, 3 * RATE)  # refused, not broken: nothing was added
            self.assertEqual(session.memo.samples, 3 * RATE)

    async def test_recordings_that_come_back_together_share_the_memory(self) -> None:
        one = session_memory.SessionMemo().size_bytes() + 3 * RATE * 4
        with mock.patch.object(session_memory, "MAX_TOTAL_BYTES", 3 * one):
            got = await asyncio.gather(*(self.add(f"back-{n}", 0, 3 * RATE) for n in range(8)), return_exceptions=True)
            self.assertEqual([type(x) for x in got].count(session_memory.SessionLimit), 5, got)
            self.assertEqual(len(self.registry), 3)
            self.assertLessEqual(self.registry.size_bytes(), 3 * one)
            self.assertEqual(self.registry._incoming, 0)

    async def test_what_still_gets_in_when_the_memory_is_full(self) -> None:
        await self.add("first", 0, 3 * RATE)
        await self.add("second", 0, 3 * RATE)
        with mock.patch.object(session_memory, "MAX_TOTAL_BYTES", self.registry.size_bytes() - 1):
            await self.add("first", 2 * RATE, 3 * RATE)  # a repeated piece needs no room
            for _ in range(40):  # both go on asking: neither is silent, so neither has to go
                self.now += 10
                for name in ("first", "second"):
                    with self.assertRaises(session_memory.SessionLimit):
                        await self.add(name, 3 * RATE, 4 * RATE)
            self.assertEqual(len(self.registry), 2)
            last = await self.registry.enter("first", None, 3 * RATE, self.sound[3 * RATE: 4 * RATE], final=True)
            self.assertEqual(last.memo.samples, 4 * RATE)
            last.finished = True
            self.registry.leave(last)
            with self.assertRaises(session_memory.SessionLimit):  # the finished one leaves, and that is not enough
                await self.add("second", 3 * RATE, 9 * RATE)
            self.assertEqual({key[1] for key in self.registry._sessions}, {"second"})

    async def test_a_request_that_waited_for_a_recording_that_left(self) -> None:
        session = await self.registry.enter("one", None, 0, self.sound[:RATE])
        goes_on = asyncio.ensure_future(self.registry.enter("one", None, RATE, self.sound[RATE: 2 * RATE]))
        starts = asyncio.ensure_future(self.registry.enter("one", None, 0, self.sound[:RATE]))
        await asyncio.sleep(0.01)
        self.registry._drop(session)
        self.registry.leave(session)
        with self.assertRaises(session_memory.SessionGap) as gap:
            await goes_on
        self.assertEqual(gap.exception.samples, 0)
        fresh = await starts
        self.assertIsNot(fresh, session)
        self.assertEqual(fresh.memo.samples, RATE)
        self.assertFalse(session.lock.locked())
        self.registry.leave(fresh)

    async def test_a_cancelled_request_leaves_the_recording_whole_and_open(self) -> None:
        slow = session_memory.Session.extend

        def extend(session, audio, offset):
            time.sleep(0.05)
            slow(session, audio, offset)

        with mock.patch.object(session_memory.Session, "extend", extend):
            request = asyncio.ensure_future(self.registry.enter("one", None, 0, self.sound[:RATE]))
            await asyncio.sleep(0.01)
            request.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await request
        session = self.registry._sessions[(None, "one")]
        self.assertEqual((session.memo.samples, session.lock.locked()), (RATE, False))

    async def test_the_pace_of_a_running_recording(self) -> None:
        session = session_memory.Session("one", None)

        def live(seconds: float, after: float) -> bool:
            self.now += after
            session.memo.samples += int(seconds * RATE)
            answer = session.is_live()
            session.computed = session.memo.samples
            return answer

        self.assertTrue(all(live(10.0, 10.0) for _ in range(30)))
        self.assertTrue(all(live(60.0, 60.0) for _ in range(5)))
        self.assertFalse(live(300.0, 20.0))  # minutes of backlog are background work
        self.assertTrue(live(10.0, 10.0))  # and a recording that is back in time is live again
        session = session_memory.Session("two", None)
        self.assertEqual([live(40.0, 1.0) for _ in range(4)], [True, True, False, False])  # a file sent in pieces

    async def test_what_a_repeated_piece_may_differ_by(self) -> None:
        session = session_memory.Session("one", None)
        session.extend(self.sound, 0)
        for difference, accepted in ((0.0, True), (0.01, True), (0.1, False)):
            again = self.sound[RATE: 3 * RATE] + difference * np.random.default_rng(2).normal(size=2 * RATE).astype(np.float32)
            with self.subTest(difference=difference):
                if accepted:
                    session.extend(again, RATE)
                else:
                    self.assertRaises(session_memory._AnotherRecording, session.extend, again, RATE)
            self.assertEqual(session.memo.samples, len(self.sound))
        np.testing.assert_array_equal(session.memo.audio(), self.sound)


class SessionMemoTests(unittest.TestCase):
    def test_a_grid_grows_and_keeps_every_row(self) -> None:
        table, rng = session_memory.GridTable(), np.random.default_rng(0)
        values, many = rng.normal(size=(500, 3)).astype(np.float32), rng.integers(0, 9, size=500)
        have: set[int] = set()
        for _ in range(40):
            rows = np.unique(rng.integers(0, 500, size=17))
            new = table.missing(rows)
            self.assertEqual(new.tolist(), [row for row in rows if row not in have])
            table.put(new, values[new], many[new])
            have.update(rows.tolist())
            for own, whole in zip(table.get(rows), (values, many)):
                np.testing.assert_array_equal(own, whole[rows])
        with self.assertRaises(RuntimeError):
            table.put(np.array([1, 2]), values[:1], many[:1])

    def test_old_results_go_and_the_size_stays_right(self) -> None:
        memo = session_memory.SessionMemo()
        empty = memo.size_bytes()
        for step in range(session_memory.STALE_STEPS + 2):
            memo.begin_step()
            keys = [("kept", 1), ("step", step)]
            new = memo.missing("text", keys)
            memo.store("text", [keys[index] for index in new], [np.zeros(1000, np.float32)] * len(new))
            self.assertEqual(len(memo.read("text", keys)), 2)
            memo.end_step()
        self.assertEqual(memo.known("text", [("kept", 1), ("step", 1), ("step", 2)])[1:][0], None)
        self.assertIsNotNone(memo.known("text", [("step", 2)])[0])
        memo.store("text", [("kept", 1)], [np.zeros(10, np.float32)])  # again: replaced, not added
        memo.forget("text", list(memo._tables["text"]))
        self.assertEqual(memo.size_bytes(), empty)

    def test_a_piece_of_the_recording_is_its_place_anything_else_its_content(self) -> None:
        memo = session_memory.SessionMemo()
        memo.append(np.arange(100, dtype=np.float32))
        audio = memo.audio()
        self.assertEqual(memo.key(audio[10:30]), (10, 20))
        copy = audio[10:30].copy()
        self.assertEqual(memo.key(copy), memo.key(audio[10:30].copy()))
        self.assertNotEqual(memo.key(copy), memo.key(audio[11:31].copy()))
        self.assertNotEqual(memo.key(copy), memo.key(copy.astype(np.float64)))


if __name__ == "__main__":
    unittest.main()
