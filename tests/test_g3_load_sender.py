"""g3_load keeps no sender in clear text (identical in every G3 repo; works with both versions of g3_load.py)."""
from __future__ import annotations

import importlib
import inspect
import subprocess
import sys

import pytest

SENDERS = ("genesis3:anna", "key:0123456789abcdef", "ip:192.0.2.7")


def _import_g3_load():
    for name in ("backend.g3_load", "omnivoice_tts_server.g3_load", "g3_load"):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError("g3_load")


g3_load = _import_g3_load()
GATEWAY = "gpu_source" not in inspect.signature(g3_load.LoadTracker).parameters  # the version of G3_VLLM


class Clock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class NoGpus:
    def read(self):
        return []


def make_tracker():
    clock = Clock()
    return clock, g3_load.LoadTracker("test", clock=clock, **({} if GATEWAY else {"gpu_source": NoGpus()}))


def texts(value, seen=None) -> list[str]:
    """Every text that can be reached from the tracker."""
    seen = set() if seen is None else seen
    if id(value) in seen or isinstance(value, type):
        return []
    seen.add(id(value))
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for pair in value.items() for part in pair for text in texts(part, seen)]
    if isinstance(value, (list, tuple, set)) or type(value).__name__ == "deque":
        return [text for part in value for text in texts(part, seen)]
    if type(value).__module__ != g3_load.__name__:
        return []
    parts = [getattr(value, name, None) for name in getattr(type(value), "__slots__", ())]
    return texts([*parts, getattr(value, "__dict__", {})], seen)


def use(clock, tracker) -> None:
    """One request that is over and one that runs, per sender, folded into the history."""
    tracker.sample()
    for sender in SENDERS:
        done = tracker.begin(sender)
        tracker.begin(sender)
        clock.now += 2
        tracker.sample()
        tracker.end(done)
    clock.now += 12
    tracker.sample()


def test_no_sender_in_clear_text_anywhere_in_the_tracker():
    clock, tracker = make_tracker()
    use(clock, tracker)
    tracker.snapshot(SENDERS[0], history=True)
    kept = texts(tracker)
    assert "test" in kept and len(kept) > 3  # the search works
    assert [text for text in kept if any(sender in text for sender in SENDERS)] == []


def test_self_and_others_are_still_told_apart():
    clock, tracker = make_tracker()
    use(clock, tracker)
    for sender in SENDERS:
        body = tracker.snapshot(sender, history=True)
        assert body["inflight"] == 3
        assert body["clients"]["self"]["inflight"] == 1 and body["clients"]["others"]["inflight"] == 2
        assert body["clients"]["self"]["busy"]["60"] > 0 and body["clients"]["others"]["busy"]["60"] > 0
        assert len(body["history"]["points"]) == 90
        assert max(point["others_busy"] for point in body["history"]["points"]) > 0
    stranger = tracker.snapshot("ip:192.0.2.99")
    assert stranger["clients"]["self"]["inflight"] == 0 and stranger["clients"]["others"]["inflight"] == 3


def test_the_kept_form_is_no_way_to_ask_as_somebody_else():
    clock, tracker = make_tracker()
    use(clock, tracker)
    for text in texts(tracker):
        assert tracker.snapshot("".join(text))["clients"]["self"]["inflight"] == 0


@pytest.mark.skipif(GATEWAY, reason="this version ends a request by its number")
def test_end_takes_what_begin_returned_or_the_sender_again():
    _, tracker = make_tracker()
    tracker.end(tracker.begin("a"))
    assert tracker.snapshot("a")["inflight"] == 0
    tracker.begin("a")
    tracker.end("a")
    assert tracker.snapshot("a")["inflight"] == 0
    with tracker.track("a"):
        assert tracker.snapshot("a")["clients"]["self"]["inflight"] == 1
    assert tracker.snapshot("a")["inflight"] == 0
    tracker.begin("~strata")  # G3_Strata asks for nobody
    assert tracker.snapshot(None)["clients"]["others"]["inflight"] == 1


def test_every_process_start_has_its_own_random_value():
    code = ("import importlib.util, sys; spec = importlib.util.spec_from_file_location('g3_load', sys.argv[1]); "
            "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
            "print(module._sender('ip:192.0.2.7'))")
    seen = {subprocess.run([sys.executable, "-c", code, g3_load.__file__], check=True, capture_output=True,
                           text=True, timeout=60).stdout for _ in range(2)}
    assert len(seen) == 2


@pytest.mark.skipif(not GATEWAY, reason="this version keeps sums only")
def test_single_requests_go_without_new_traffic():
    clock, tracker = make_tracker()
    use(clock, tracker)
    assert len(tracker._records) == 3
    clock.now += 61
    tracker.sample()
    assert len(tracker._records) == 0
