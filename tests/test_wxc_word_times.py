"""No word of a recording with speaker separation gets lost: numbers, signs, Cyrillic, a failed alignment."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from backend import genesis_whisper_server_v2 as v2
from backend import genesis_whisper_server_wxc as wxc

EVERYWHERE = (float("-inf"), float("inf"))


def place(tokens, times, chunk=(0.0, 10.0), bounds=EVERYWHERE):
    return wxc._chunk_words(tokens, times, chunk, bounds)


def spans(words):
    return [(round(word["t0"], 2), round(word["t1"], 2)) for word in words]


class RomanizationTests(unittest.TestCase):
    def test_german_words_are_spelled_as_before(self) -> None:
        self.assertEqual([wxc._normalize_word(w) for w in ("Übergröße,", "schön!", "GmbH")], ["ubergrosse", "schon", "gmbh"])

    def test_accents_cyrillic_and_greek_use_the_letters_of_the_model(self) -> None:
        words = ("été", "Łódź", "Привіт,", "їжак", "щойно", "мій", "Кирилл", "Καλημέρα", "4.500", "%")
        self.assertEqual(
            [wxc._normalize_word(w) for w in words],
            ["ete", "lodz", "privit", "izhak", "shchoino", "mii", "kirill", "kalimera", "", ""],
        )


class PlacementTests(unittest.TestCase):
    def test_a_number_follows_the_word_before_it(self) -> None:
        words = place(["liegt", "bei", "4.500", "Euro."], [(1.0, 1.3), (1.4, 1.6), None, (3.2, 3.6)])
        self.assertEqual([w["word"] for w in words], ["liegt", "bei", "4.500", "Euro."])
        self.assertEqual(spans(words), [(1.0, 1.3), (1.4, 1.6), (1.6, 2.8), (3.2, 3.6)])
        self.assertEqual([bool(w.get("estimated")) for w in words], [False, False, True, False])

    def test_after_a_sentence_end_it_goes_with_the_next_word(self) -> None:
        words = place(["Gut.", "15", "Euro"], [(0.0, 0.5), None, (5.0, 5.4)])
        self.assertEqual(spans(words)[1], (4.4, 5.0))

    def test_a_number_that_is_a_sentence_sits_between_its_neighbours(self) -> None:
        words = place(["viele?", "150.", "Danke."], [(0.0, 1.0), None, (4.9, 5.4)])
        self.assertEqual(spans(words)[1], (2.5, 3.4))
        # "45." looks like an ordinal, but it may be the answer of someone else.
        words = place(["alt?", "45.", "Danke."], [(0.0, 1.0), None, (4.9, 5.4)])
        self.assertEqual(spans(words)[1], (2.65, 3.25))

    def test_the_number_after_a_sentence_end_leaves_the_word_before(self) -> None:
        words = place(["biete", "20.", "30.", "Gut."], [(0.0, 1.0), None, None, (5.0, 5.4)])
        self.assertEqual(spans(words)[1:3], [(1.0, 1.6), (3.0, 3.6)])
        words = place(["waren", "20.", "2026", "werden"], [(0.0, 1.0), None, None, (5.0, 5.4)])
        self.assertEqual(spans(words)[1:3], [(1.0, 1.6), (3.8, 5.0)])

    def test_the_edges_of_the_chunk_bound_the_first_and_the_last_run(self) -> None:
        self.assertEqual(spans(place(["150.", "Gut."], [None, (5.0, 5.5)], (2.0, 8.0)))[0], (2.0, 2.9))
        self.assertEqual(spans(place(["Gut.", "150."], [(2.0, 2.5), None], (2.0, 8.0)))[1], (7.1, 8.0))
        self.assertEqual(spans(place(["30", "Leute"], [None, (5.0, 5.5)], (2.0, 8.0)))[0], (4.4, 5.0))

    def test_a_narrow_gap_is_shared(self) -> None:
        words = place(["um", "15", "%", "mehr"], [(1.0, 1.2), None, None, (1.8, 2.0)])
        self.assertEqual(spans(words)[1:3], [(1.2, 1.6), (1.6, 1.8)])

    def test_nothing_measured_spreads_over_the_chunk(self) -> None:
        words = place(["مرحبا", "بكم"], [None, None], (10.0, 14.0))
        self.assertEqual((words[0]["t0"], round(words[1]["t1"], 6)), (10.0, 14.0))
        self.assertTrue(all(w["estimated"] for w in words))

    def test_a_run_belongs_to_the_chunk_of_its_word(self) -> None:
        # "Euro" is audible in both chunks; only the owner of the word keeps the number that goes with it.
        left = place(["kostet", "45"], [(9.0, 9.98), None], (0.0, 10.0), (float("-inf"), 10.0))
        self.assertEqual([w["word"] for w in left], ["kostet", "45"])
        stray = place(["45", "Euro"], [None, (9.8, 9.9)], (10.0, 20.0), (10.0, float("inf")))
        self.assertEqual(stray, [])
        beyond = place(["Ende", "45"], [(10.1, 10.3), None], (0.0, 10.0), (float("-inf"), 10.0))
        self.assertEqual(beyond, [])


class SentenceTests(unittest.TestCase):
    def sentences(self, *tokens):
        words = [{"t0": i * 0.5, "t1": i * 0.5 + 0.4, "word": t, "speaker": "S0"} for i, t in enumerate(tokens)]
        return [s["text"] for s in wxc.words_to_sentences(words, [])]

    def test_an_ordinal_does_not_end_the_sentence(self) -> None:
        self.assertEqual(self.sentences(*"Am 21. November kommt der 3. Zug.".split()), ["Am 21. November kommt der 3. Zug."])

    def test_a_year_and_a_price_do(self) -> None:
        self.assertEqual(self.sentences(*"Das war 2026. Es kostet 4.500. Gut.".split()),
                         ["Das war 2026.", "Es kostet 4.500.", "Gut."])


class SearchTests(unittest.TestCase):
    """The searches give what comparing everything with everything gives (the loops they replaced)."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(5)

    def spans(self, most, longest=12):
        """Spans in order of their starts, on a coarse grid: equal starts, touching and nested ones are common."""

        starts = np.sort(self.rng.integers(0, 40, size=self.rng.integers(0, most)))
        return [(int(start) * 500, (int(start) + int(self.rng.integers(0, longest))) * 500) for start in starts]

    def words(self):
        at = self.rng.integers(-4, 100, size=30) * 250
        return [{"t0": int(t) / 1000, "t1": (int(t) + int(self.rng.integers(0, 4)) * 250) / 1000, "word": "a"} for t in at]

    def test_the_speaker_of_a_word(self) -> None:
        for _ in range(400):
            turns = [{"start_ms": a, "end_ms": b, "speaker_id": f"S{n}"} for n, (a, b) in enumerate(self.spans(9))]
            words = self.words()
            wxc.assign_words_to_turns(words, turns)
            for word in words:
                mid = (word["t0"] + word["t1"]) / 2
                inside = [t for t in turns if t["start_ms"] / 1000 <= mid <= t["end_ms"] / 1000]
                nearest = min(turns, default={"speaker_id": "UNKNOWN"}, key=lambda t: (
                    t["start_ms"] / 1000 - mid if mid < t["start_ms"] / 1000 else mid - t["end_ms"] / 1000))
                self.assertEqual(word["speaker"], (inside or [nearest])[0]["speaker_id"], (mid, turns))

    def test_the_language_cuts_of_a_region(self) -> None:
        for _ in range(400):
            spans = [(a / 1000, b / 1000, "de" if n % 3 else "en") for n, (a, b) in enumerate(self.spans(9))]
            edges = np.unique(self.rng.integers(0, 90, size=8))
            regions = [(a / 4, b / 4) for a, b in zip(edges[0::2].tolist(), edges[1::2].tolist())]
            chunks, languages = wxc.build_language_superchunks(regions, spans)
            pieces = []
            for start, end in regions:
                points = sorted({start, end} | {p for a, b, _ in spans for p in (a, b) if start < p < end})
                labelled = []
                for a, b in zip(points, points[1:]):
                    middle, order = (a + b) / 2, sorted(spans)
                    inside = [s for s in order if s[0] <= middle <= s[1]]
                    nearest = min(order, default=None, key=lambda s: s[0] - middle if middle < s[0] else middle - s[1])
                    language = (inside or [nearest])[0]
                    if language and labelled and labelled[-1][2] == language[2]:
                        labelled[-1][1] = b
                    elif language:
                        labelled.append([a, b, language[2]])
                pieces.extend(wxc._absorb_language_slivers(labelled))
            pieces = wxc._absorb_short_language_runs(pieces)
            if spans:
                # the chunks join pieces of one language and nothing else
                self.assertEqual([(a, l) for (a, _), l in zip(chunks, languages)],
                                 [(a, l) for a, _, l in pieces if any(a == c for c, _ in chunks)])
                for a, b, language in pieces:
                    chunk = next(n for n, (c, d) in enumerate(chunks) if c <= a and b <= d)
                    self.assertEqual(languages[chunk], language)
            else:
                self.assertEqual((chunks, languages), (wxc.build_superchunks(regions), []))

    def test_a_sentence_in_an_overlap(self) -> None:
        for _ in range(400):
            overlaps = [{"start_ms": a, "end_ms": b} for a, b in self.spans(7, 4)]
            words = [dict(word, speaker=f"S{n}") for n, word in enumerate(self.words())]  # every word its own sentence
            sentences = wxc.words_to_sentences(words, overlaps)
            self.assertEqual(len(sentences), len(words))
            for word, sentence in zip(words, sentences):
                expected = any(o["start_ms"] / 1000 < word["t1"] and o["end_ms"] / 1000 > word["t0"] for o in overlaps)
                self.assertEqual(bool(sentence["overlap"]), expected, (word, overlaps))

    def test_the_language_of_a_moment(self) -> None:
        for _ in range(200):
            edges = np.unique(self.rng.integers(0, 30, size=self.rng.integers(1, 8))) * 1.0
            bounds = [float("-inf"), *edges.tolist(), float("inf")]
            languages = [f"l{n}" for n in range(len(bounds) - 1)]
            for moment in [*edges, *(self.rng.random(8) * 32 - 1)]:
                expected = next(l for n, l in enumerate(languages) if bounds[n] < moment <= bounds[n + 1])
                self.assertEqual(v2._chunk_language_at(float(moment), bounds, languages), expected, (moment, bounds))


class AlignChunkTests(unittest.TestCase):
    def run_slice(self, text, aligner=None):
        seen: list[list[str]] = []

        def tokenizer(words):
            seen.append(list(words))
            return [[1] for _ in words]

        def in_order(_emission, tokens):
            return [[SimpleNamespace(start=10 * i, end=10 * i + 5)] for i in range(len(tokens))]

        components = {
            "model": lambda clip: (torch.zeros((1, 200, 4)), None),
            "tokenizer": tokenizer,
            "aligner": aligner or in_order,
            "device": torch.device("cpu"),
            "dtype": torch.float32,
        }
        with (
            mock.patch.object(wxc, "shared_gpu_lease", new=contextmanager(lambda: (yield))),
            mock.patch.object(wxc, "_load_mms", return_value=components),
        ):
            words = wxc.align_chunk_slice([0], np.zeros(16000 * 4, np.float32), [(0.0, 4.0)], [text], list(EVERYWHERE))
        return words, seen

    def test_numbers_and_signs_stay_in_the_text(self) -> None:
        text = "Das Angebot liegt bei 4.500 € und 15 % Rabatt."
        words, seen = self.run_slice(text)
        self.assertEqual(" ".join(w["word"] for w in words), text)
        self.assertEqual(seen, [["das", "angebot", "liegt", "bei", "und", "rabatt"]])
        self.assertEqual([w["word"] for w in words if w.get("estimated")], ["4.500", "€", "15", "%"])
        self.assertTrue(all(a["t0"] <= b["t0"] for a, b in zip(words, words[1:])))

    def test_ukrainian_words_are_measured(self) -> None:
        words, seen = self.run_slice("Добрий день, це Олена.")
        self.assertEqual([w["word"] for w in words], ["Добрий", "день,", "це", "Олена."])
        self.assertEqual(seen, [["dobrii", "den", "tse", "olena"]])
        self.assertFalse(any(w.get("estimated") for w in words))

    def test_a_failed_alignment_keeps_the_text(self) -> None:
        def broken(_emission, _tokens):
            raise RuntimeError("targets length is too long for CTC")

        with mock.patch("sys.stderr"):
            words, _ = self.run_slice("Hallo zusammen, es sind 30 Leute.", aligner=broken)
        self.assertEqual(" ".join(w["word"] for w in words), "Hallo zusammen, es sind 30 Leute.")
        self.assertTrue(all(w["estimated"] for w in words))
        self.assertAlmostEqual(words[-1]["t1"], 4.0)

    def test_dashes_and_dots_are_no_words(self) -> None:
        words, _ = self.run_slice("– Ja … ♪ gut -")
        self.assertEqual([w["word"] for w in words], ["Ja", "gut"])


if __name__ == "__main__":
    unittest.main()
