"""The shared debug switch (g3_debug.py) on a small fake app and real sockets: no model, no GPU, no network.
Identical in every G3 repo."""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import os
import re
import socket
import ssl
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import pytest

SECRET = "Mein Geheimtext 4711"


def _import(name: str):
    for full in (f"backend.{name}", f"omnivoice_tts_server.{name}", name):
        try:
            return importlib.import_module(full)
        except ModuleNotFoundError as exc:
            if exc.name not in (full, full.split(".")[0]):
                raise
    raise ModuleNotFoundError(name)


g3_debug = _import("g3_debug")
needs_modes = pytest.mark.skipif(os.name == "nt", reason="permission bits mean nothing on Windows")


class FakeTime:
    def __init__(self) -> None:
        self.wall, self.mono = 1_800_000_000.0, 5000.0

    def time(self) -> float:
        return self.wall

    def monotonic(self) -> float:
        return self.mono

    def sleep(self, _seconds: float) -> None:
        pass

    def pass_(self, seconds: float) -> None:
        self.wall += seconds
        self.mono += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = FakeTime()
    monkeypatch.setattr(g3_debug, "time", fake)
    return fake


@pytest.fixture(autouse=True)
def clean():
    yield
    g3_debug.stop()
    g3_debug._mode = None


@pytest.fixture
def place(tmp_path_factory) -> Path:
    """An empty folder: the conftest.py of some repos puts files into tmp_path."""
    return tmp_path_factory.mktemp("g3_debug")


@pytest.fixture
def make(place):
    modes = []

    def build(**kwargs):
        mode = g3_debug.DebugMode(kwargs.pop("folder", place), records="sender, time", **kwargs)
        modes.append(mode)
        return mode

    yield build
    for mode in modes:
        mode.stop()


def link(target: Path, name: Path) -> None:
    try:
        name.symlink_to(target)
    except OSError:
        pytest.skip("links need a privilege on Windows")


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


# ---------------------------------------------------------------- state


def test_off_without_a_state_file(make, place):
    mode = make()
    assert mode.is_on() is False
    assert mode.payload() == {"on": False, "until": None, "records": "sender, time"}
    assert mode.write("access", client="192.0.2.7") is False
    assert names(place) == []


@pytest.mark.parametrize("content", [
    "", "{", "null", "[]", "{}", '{"on": true}', '{"until": null}', '{"until": 1800003600}', '{"on": false, "until": null}',
    '{"on": 1, "until": null}', '{"on": "true", "until": null}', '{"on": true, "until": true}',
    '{"on": true, "until": "1800003600"}', '{"on": true, "until": NaN}', '{"on": true, "until": Infinity}',
    '{"on": true, "until": 1' + "0" * 400 + "}", '{"on": true, "until": -5}', '{"on": true, "until": 0}',
    '{"on": true, "until": 1800000000}',  # now
    '{"on": true, "until": 1799999999}', '{"on": true, "until": 1800090000}',  # over 24 h: nobody switched that on
    "[" * 4000, '{"on": true, "until": null' + " " * 5000 + "}", "\xff\xfe",
], ids=lambda content: content[:40] or "empty")
def test_unusable_or_expired_state_is_off(make, place, clock, content):
    (place / "debug.json").write_bytes(content.encode("latin-1"))
    mode = make()
    assert mode.is_on() is False and mode.payload()["until"] is None
    mode.start()
    assert names(place) == []


@pytest.mark.parametrize("hours, until", [(1, 1_800_003_600), (8, 1_800_028_800), (24, 1_800_086_400), (None, None)])
def test_switched_on_it_survives_a_restart_until_its_end(make, place, clock, hours, until):
    assert make().switch(True, hours) == {"on": True, "until": until, "records": "sender, time"}
    assert json.loads((place / "debug.json").read_text()) == {"on": True, "until": until}
    assert names(place) == ["debug.json"]
    after_restart = make()
    assert after_restart.is_on() and after_restart.payload()["until"] == until
    clock.pass_((hours or 1000) * 3600 - 1)
    assert after_restart.is_on() and make().is_on()
    clock.pass_(1)
    assert after_restart.is_on() is (hours is None) and make().is_on() is (hours is None)


def test_one_hour_is_the_default(make, clock):
    assert make().switch(True)["until"] == 1_800_003_600


@pytest.mark.parametrize("on, hours", [(True, 2), (True, 0), (True, -1), (True, True), (True, 1.0), (True, "1"),
                                       (True, 48), (1, 1), ("true", 1), (None, 1), (0, 1)])
def test_other_values_are_refused_and_change_nothing(make, place, on, hours):
    mode = make()
    with pytest.raises(ValueError):
        mode.switch(on, hours)
    assert not mode.is_on() and names(place) == []


def test_a_clock_that_is_set_back_does_not_make_it_longer(make, clock):
    mode = make()
    mode.switch(True, 1)
    clock.pass_(1800)
    clock.wall -= 36_000
    assert mode.is_on()
    clock.pass_(1800)
    assert not mode.is_on()


def test_state_that_cannot_be_saved_leaves_debug_off(make, place):
    (place / "file").write_text("x")
    mode = make(folder=place / "file" / "data")
    with pytest.raises(g3_debug.DebugError, match="could not be written"):
        mode.switch(True)
    assert not mode.is_on()


def test_a_link_as_state_file_is_not_followed(make, place):
    target = place / "elsewhere.json"
    target.write_text('{"on": true, "until": null}')
    folder = place / "data"
    folder.mkdir()
    link(target, folder / "debug.json")
    mode = make(folder=folder)
    assert not mode.is_on()
    mode.start()
    assert target.read_text() == '{"on": true, "until": null}'
    mode.switch(True)  # replaces the link
    assert not (folder / "debug.json").is_symlink() and target.read_text() == '{"on": true, "until": null}'


# ---------------------------------------------------------------- deleting


def test_start_with_debug_off_deletes_its_own_files_and_nothing_else(make, place, clock):
    keep = ["accounts.json", "service.log", "debug.log.2", "debug.log.bak", "voices", "tls", "rerank_log.jsonl.2"]
    for name in ["debug.log", "debug.log.1", "rerank_log.jsonl", "rerank_log.jsonl.1", *keep[:4], keep[6]]:
        (place / name).write_text(SECRET)
    for name in keep[4:6]:
        (place / name).mkdir()
        (place / name / "debug.log").write_text("x")
    (place / "debug.json").write_text('{"on": true, "until": 1799999999}')  # expired while the service was down
    mode = make(legacy_files=[place / "rerank_log.jsonl", place / "rerank_log.jsonl.1", place / "missing"])
    assert len(names(place)) == 12  # setting it up deletes nothing, tests may import the service
    mode.start()
    assert names(place) == sorted(keep)
    assert (place / "voices" / "debug.log").exists() and (place / "tls" / "debug.log").exists()


def test_start_with_debug_on_keeps_everything_until_it_ends(make, place, clock):
    make().switch(True, 1)
    (place / "debug.log").write_text("")
    (place / "old.jsonl").write_text(SECRET)
    calls = []
    mode = make(legacy_files=[place / "old.jsonl"], prune=[calls.append], on_off=[lambda: calls.append("off")])
    mode._tick()
    assert mode.write("note", text="kept") and names(place) == ["debug.json", "debug.log", "old.jsonl"]
    assert calls == []
    clock.pass_(3600)
    assert mode.write("note", text="late") is False
    mode._tick()
    assert names(place) == [] and calls == ["off", 285.0]


def test_switching_off_deletes_and_cleans_in_the_call(make, place):
    calls = []
    mode = make(prune=[lambda age: calls.append(("prune", age))], on_off=[lambda: calls.append("off")])
    mode.start()
    calls.clear()
    mode.switch(True, None)
    assert mode.write("transcript", text=SECRET, client="192.0.2.7")
    (place / "debug.log.1").write_text(SECRET)
    assert calls == []
    assert mode.switch(False) == {"on": False, "until": None, "records": "sender, time"}
    assert calls == ["off", ("prune", 285.0)] and names(place) == []
    mode.switch(False)  # once more: everything again
    assert calls == ["off", ("prune", 285.0)] * 2


def test_switching_off_reports_what_is_left_and_keeps_trying(make, place, monkeypatch, clock):
    mode = make()
    mode.start()
    mode.switch(True)
    mode.write("note", text=SECRET)
    real_unlink = os.unlink

    def refuse(path, *args, **kwargs):
        raise PermissionError(13, "in use", str(path))

    monkeypatch.setattr(g3_debug.os, "unlink", refuse)
    mode.switch(False)  # it can still be emptied
    assert (place / "debug.log").read_bytes() == b"" == (place / "debug.json").read_bytes()
    real_open = os.open
    monkeypatch.setattr(g3_debug.os, "open", refuse)
    with pytest.raises(g3_debug.DebugError, match=r"off, but .*: debug\.log, debug\.json\. "):
        mode.switch(False)
    assert not mode.is_on()
    monkeypatch.setattr(g3_debug.os, "unlink", real_unlink)
    monkeypatch.setattr(g3_debug.os, "open", real_open)
    clock.pass_(10)
    mode._tick()
    assert names(place) == []


def test_links_and_folders_are_left_alone(make, place, capfd):
    outside = place / "outside.txt"
    outside.write_text("important")
    folder = place / "data"
    (folder / "old.jsonl").mkdir(parents=True)
    link(outside, folder / "debug.log")
    link(outside, folder / "legacy.jsonl")
    mode = make(folder=folder, legacy_files=[folder / "old.jsonl", folder / "legacy.jsonl"])
    mode.start()
    assert outside.read_text() == "important" and (folder / "legacy.jsonl").is_symlink()
    assert (folder / "old.jsonl").is_dir() and "is a link or not a file" in capfd.readouterr().err
    mode.switch(True)
    assert mode.write("note", text=SECRET) is False
    assert outside.read_text() == "important"


def test_cleanup_runs_without_requests_and_well_within_5_minutes(make, clock):
    ages, other = [], []
    mode = make(prune=[ages.append], always=[lambda: other.append(1)])
    mode.start()
    ages.clear(), other.clear()
    for _ in range(300):
        clock.pass_(1)
        mode._tick()
    assert ages == [285.0] * 30 and len(other) == 30
    assert g3_debug.MAX_AGE_S + g3_debug.CLEANUP_EVERY_S + g3_debug.CHECK_EVERY_S < 300
    mode.switch(True)
    ages.clear(), other.clear()
    for _ in range(60):
        clock.pass_(1)
        mode._tick()
    assert ages == [] and len(other) == 6


def test_a_failing_cleanup_function_stops_neither_the_others_nor_the_thread(make, monkeypatch, capfd):
    monkeypatch.setattr(g3_debug, "CHECK_EVERY_S", 0.01)
    monkeypatch.setattr(g3_debug, "CLEANUP_EVERY_S", 0.01)
    calls = []

    def broken(_age):
        raise ValueError(SECRET)

    make(prune=[broken, calls.append]).start()
    deadline = time.monotonic() + 10
    while len(calls) < 5 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(calls) >= 5
    err = capfd.readouterr().err
    assert err.count("cleanup function failed: ValueError at test_g3_debug.py:") == 1 and SECRET not in err


def test_the_thread_notices_the_end_by_itself(make, place, monkeypatch):
    monkeypatch.setattr(g3_debug, "CHECK_EVERY_S", 0.02)
    (place / "debug.json").write_text(json.dumps({"on": True, "until": time.time() + 0.6}))
    mode = make()
    mode.start()
    mode.start()  # idempotent
    assert [t.name for t in threading.enumerate()].count("g3-debug") == 1
    assert mode.write("note", text=SECRET) and (place / "debug.log").exists()
    deadline = time.monotonic() + 10
    while names(place) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert names(place) == []
    mode.stop()
    assert "g3-debug" not in [t.name for t in threading.enumerate()]


def test_running_requests_never_create_the_file_again(make, place):
    mode = make()
    stop = threading.Event()

    def request():
        while not stop.is_set():
            mode.write("transcript", text=SECRET * 20)
            time.sleep(0.0005)

    threads = [threading.Thread(target=request) for _ in range(6)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(40):
            mode.switch(True)
            deadline = time.monotonic() + 10
            while not (place / "debug.log").exists():
                assert time.monotonic() < deadline
            mode.switch(False)
            time.sleep(0.003)
            assert names(place) == []
    finally:
        stop.set()
        for thread in threads:
            thread.join(10)


def test_a_second_process_follows_the_switch_without_touching_it(make, place, clock):
    owner, follower = make(), make(follow=True, log_name="debug-strata.log")
    follower.start()
    owner.switch(True, 8)
    follower._tick()
    assert follower.is_on() and follower.payload()["until"] == owner.payload()["until"]
    assert owner.write("a", x=1) and follower.write("b", x=2)
    assert names(place) == ["debug-strata.log", "debug.json", "debug.log"]
    with pytest.raises(g3_debug.DebugError):
        follower.switch(False)
    owner.switch(False)
    follower._tick()
    assert not follower.is_on() and names(place) == []
    (place / "debug.json").write_text('{"on": true, "until": 1}')
    clock.pass_(10)
    follower._tick()
    assert names(place) == ["debug.json"]  # the owner deletes it


# ---------------------------------------------------------------- debug.log


def test_lines_are_json_with_time_and_kind(make, place):
    mode = make()
    mode.switch(True)
    assert mode.write("transcript", text="Grüße\nZeile 2 \ud800", path=Path("a.wav"), seconds=1.5)
    entry, = lines(place / "debug.log")
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}[+-]\d\d:\d\d", entry.pop("time"))
    assert entry == {"kind": "transcript", "text": "Grüße\nZeile 2 ?", "path": "a.wav", "seconds": 1.5}


def test_a_value_that_cannot_be_written_does_not_disturb_the_request(make, capfd):
    class Broken:
        def __str__(self):
            raise ValueError(SECRET)

    mode = make()
    mode.switch(True)
    assert mode.write("note", value=Broken()) is False
    assert mode.write("note", value=1) is True
    assert SECRET not in capfd.readouterr().err


def test_size_is_limited_to_one_file_and_one_older_one(make, place, monkeypatch):
    monkeypatch.setattr(g3_debug, "MAX_BYTES", 5000)
    monkeypatch.setattr(g3_debug, "MAX_LINE", 1000)
    mode = make()
    mode.switch(True)
    for number in range(200):
        assert mode.write("note", number=number, text="x" * 100)
    assert mode.write("long", text="ü" * 5000)
    assert names(place) == ["debug.json", "debug.log", "debug.log.1"]
    assert (place / "debug.log").stat().st_size <= 5000 and (place / "debug.log.1").stat().st_size <= 5000
    newest = (place / "debug.log").read_text(encoding="utf-8", errors="replace").splitlines()
    assert json.loads(newest[-2])["number"] == 199 and newest[-1].endswith(" ...[cut]") and len(newest[-1]) < 1020


@needs_modes
def test_only_the_owner_can_read_the_logs(make, place):
    old = os.umask(0)
    try:
        mode = make()
        mode.switch(True)
        mode.write("note", text=SECRET)
        assert (place / "debug.log").stat().st_mode & 0o777 == 0o600
        (place / "debug.log").chmod(0o644)
        mode.write("note", text=SECRET)
        assert (place / "debug.log").stat().st_mode & 0o777 == 0o600
        assert (place / "debug.json").stat().st_mode & 0o777 == 0o644
    finally:
        os.umask(old)


def test_logs_may_live_in_another_folder(make, place):
    mode = make(folder=place / "data", log_folder=place / "logs")
    mode.switch(True)
    mode.write("note", x=1)
    assert names(place / "data") == ["debug.json"] and names(place / "logs") == ["debug.log"]
    mode.switch(False)
    assert names(place / "data") == [] == names(place / "logs")


# ---------------------------------------------------------------- errors and logging


def fail(text: str) -> None:
    raise RuntimeError(text)


def caught(function, *args) -> BaseException:
    try:
        function(*args)
    except BaseException as exc:  # noqa: BLE001
        return exc
    raise AssertionError("no error")


def test_describe_names_type_and_place_only():
    assert re.fullmatch(r"RuntimeError at test_g3_debug\.py:\d+ \(fail\)", g3_debug.describe(caught(fail, SECRET)))
    assert g3_debug.describe(ValueError(SECRET)) == "ValueError"
    assert g3_debug.describe(caught(open, "/no/" + SECRET)).startswith("FileNotFoundError[ENOENT] at test_g3_debug.py:")
    foreign = g3_debug.describe(caught(json.loads, "{" + SECRET))
    assert re.fullmatch(r"JSONDecodeError at decoder\.py:\d+ \(\w+\), called from test_g3_debug\.py:\d+ \(caught\)", foreign)


def test_trace_has_causes_and_groups_but_no_texts():
    def chained():
        try:
            fail(SECRET)
        except RuntimeError as exc:
            raise KeyError(SECRET) from exc

    text = g3_debug.trace(caught(chained))
    assert text.startswith("KeyError\n") and "\nafter RuntimeError\n" in text and "in fail" in text
    assert SECRET not in text

    def endless(depth):
        endless(depth + 1)

    text = g3_debug.trace(caught(endless, 0))
    assert text.startswith("RecursionError\n") and len(text.splitlines()) < 50 and " more" in text
    if sys.version_info >= (3, 11):
        text = g3_debug.trace(ExceptionGroup(SECRET, [ValueError(SECRET), caught(fail, SECRET)]))  # noqa: F821
        assert "part ValueError" in text and "part RuntimeError" in text and SECRET not in text


class Stream(list):
    write = list.append

    def flush(self):
        pass

    def text(self) -> str:
        return "".join(self)


@pytest.fixture
def service_log():
    stream = Stream()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger = logging.getLogger("g3_debug_test_service")
    logger.addHandler(handler)
    yield logging.getLogger("g3_debug_test_service.api"), handler, stream
    logger.removeHandler(handler)


def test_tracebacks_in_the_normal_log_have_no_values(make, place, service_log):
    logger, handler, stream = service_log
    before = handler.formatter
    mode = make()
    mode.start()
    records = []
    probe = logging.Handler()
    probe.emit = records.append
    logger.addHandler(probe)
    try:
        fail(SECRET)
    except RuntimeError:
        logger.exception("request failed")
        logger.exception("request failed again")
    logger.removeHandler(probe)
    text = stream.text()
    assert text.startswith("ERROR g3_debug_test_service.api: request failed\nRuntimeError\n") and "in fail" in text
    assert SECRET not in text
    assert str(records[0].exc_info[1]) == SECRET  # other handlers get the record as it was
    mode.switch(True)
    try:
        fail(SECRET)
    except RuntimeError:
        logger.exception("request failed")
    assert SECRET not in stream.text()  # never in the normal log, debug or not
    entry = lines(place / "debug.log")[-1]
    assert entry["kind"] == "error" and entry["message"] == "request failed" and SECRET in entry["text"]
    mode.stop()
    assert handler.formatter is before


def test_errors_of_forgotten_tasks_do_not_quote_the_input(make, service_log):
    _, handler, stream = service_log
    logger = logging.getLogger("asyncio")
    logger.addHandler(handler)
    try:
        make().start()

        async def main():
            async def job():
                fail(SECRET)

            task = asyncio.ensure_future(job())
            await asyncio.sleep(0.01)
            del task

        asyncio.run(main())
        import gc

        gc.collect()
        assert "ERROR asyncio: Task exception was never retrieved\nRuntimeError\n" in stream.text()
        assert SECRET not in stream.text()
    finally:
        logger.removeHandler(handler)


def test_websocket_lines_of_uvicorn_carry_no_address(make, place, service_log):
    _, handler, stream = service_log
    logger = logging.getLogger("uvicorn.error")
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        mode = make()
        mode.start()
        logger.info('%s - "WebSocket %s" 403', "192.0.2.7:5000", "/ws?key=abc")
        logger.info("Application startup complete.")
        assert stream.text() == "INFO uvicorn.error: Application startup complete.\n"
        mode.switch(True)
        logger.info('%s - "WebSocket %s" [accepted]', "192.0.2.7:5000", "/ws?key=abc")
        entry = lines(place / "debug.log")[-1]
        assert (entry["client"], entry["method"], entry["path"]) == ("192.0.2.7:5000", "WebSocket", "/ws")
        assert "192.0.2.7" not in stream.text()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


# ---------------------------------------------------------------- errors that nobody catches


@pytest.fixture
def python_hooks(monkeypatch):
    """The hooks of Python itself: pytest sets its own ones."""
    monkeypatch.setattr(threading, "excepthook", threading.__excepthook__)
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    monkeypatch.setattr(sys, "unraisablehook", sys.__unraisablehook__)


def hooks() -> tuple:
    return threading.excepthook, sys.excepthook, sys.unraisablehook


def in_thread(function, *args) -> None:
    thread = threading.Thread(target=function, args=args, name="worker " + SECRET)
    thread.start()
    thread.join()


class Broken:
    def __repr__(self):
        return SECRET

    def __del__(self):
        fail(SECRET)


def crash_everywhere() -> None:
    in_thread(fail, SECRET)
    Broken()
    sys.excepthook(*(lambda exc: (type(exc), exc, exc.__traceback__))(caught(fail, SECRET)))


NAMES = ["threading.excepthook", "sys.unraisablehook", "sys.excepthook"]


def test_uncaught_errors_show_type_and_place_only(make, place, python_hooks, capfd):
    before = hooks()
    mode = make()
    mode.start()
    mode.start()  # a second start must not stack them
    crash_everywhere()
    err = capfd.readouterr().err
    assert re.findall(r"uncaught error \((\S+)\): RuntimeError\n", err) == NAMES
    assert err.count(", in fail\n") == 3 and SECRET not in err
    assert not (place / "debug.log").exists()
    mode.switch(True)
    crash_everywhere()
    err = capfd.readouterr().err
    assert err.count("uncaught error") == 3 and SECRET not in err  # never in the normal log, debug or not
    entries = [entry for entry in lines(place / "debug.log") if entry["kind"] == "error"]
    assert [entry["logger"] for entry in entries] == NAMES
    assert all(f"RuntimeError: {SECRET}\n" in entry["text"] for entry in entries)
    assert [entry["message"] for entry in entries] == ["worker " + SECRET, "Broken.__del__", ""]
    mode.switch(False)
    crash_everywhere()
    assert SECRET not in capfd.readouterr().err and not (place / "debug.log").exists()
    mode.stop()
    assert hooks() == before


def test_a_start_after_the_thread_died_does_not_stack_the_hooks(make, python_hooks, capfd):
    before = hooks()
    mode = make()
    mode.start()
    mode._stop.set()
    mode._thread.join()  # as in a forked child
    mode.start()
    in_thread(fail, SECRET)
    assert capfd.readouterr().err.count("uncaught error") == 1
    mode.stop()
    assert hooks() == before


def test_a_thread_may_still_end_with_sys_exit(make, python_hooks, capfd):
    make().start()
    in_thread(sys.exit, SECRET)
    assert capfd.readouterr().err == ""


def test_an_uncaught_error_without_a_value_is_reported_too(make, python_hooks, capfd):
    make().start()
    threading.excepthook(threading.ExceptHookArgs((ValueError, None, None, None)))
    assert "uncaught error (threading.excepthook): ValueError\n" in capfd.readouterr().err


def test_hooks_of_others_are_called_without_the_text_and_come_back(make, place, monkeypatch, python_hooks, capfd):
    calls = []
    monkeypatch.setattr(threading, "excepthook",
                        lambda args: calls.append((args.exc_type, args.exc_value, args.thread)))
    monkeypatch.setattr(sys, "excepthook", lambda kind, error, _place: calls.append((kind, error, None)))
    monkeypatch.setattr(sys, "unraisablehook", lambda args: calls.append((args.exc_type, args.exc_value, args.object)))
    before = hooks()
    mode = make()
    mode.start()
    for on in (False, True):
        mode.switch(on)
        calls.clear()
        crash_everywhere()
        assert [kind for kind, _, _ in calls] == [RuntimeError] * 3
        assert all(type(error) is RuntimeError and str(error) == "" and error.__traceback__ for _, error, _ in calls)
        assert isinstance(calls[0][2], threading.Thread) and calls[1][2] is None
    assert SECRET not in capfd.readouterr().err
    mode.stop()
    assert hooks() == before


def test_a_failing_hook_of_others_is_reported_without_its_text(make, monkeypatch, python_hooks, capfd):
    monkeypatch.setattr(threading, "excepthook", lambda args: fail(SECRET))
    make().start()
    in_thread(fail, SECRET)
    err = capfd.readouterr().err
    assert "uncaught error (threading.excepthook): RuntimeError" in err and "set before this module failed" in err
    assert SECRET not in err


def test_a_hook_that_was_set_later_stays_and_nothing_runs_in_circles(make, monkeypatch, python_hooks, capfd):
    calls = []
    mode = make()
    mode.start()
    ours = threading.excepthook

    def later(args):
        calls.append(args.exc_type)
        ours(args)

    monkeypatch.setattr(threading, "excepthook", later)
    mode.stop()
    assert threading.excepthook is later
    in_thread(fail, "plain")
    assert calls == [RuntimeError] and "RuntimeError: plain" in capfd.readouterr().err  # stopped: Python's own again
    mode.start()
    in_thread(fail, SECRET)
    err = capfd.readouterr().err
    assert len(calls) == 2 and err.count("uncaught error") == 1 and SECRET not in err
    mode.stop()
    assert threading.excepthook is later


def test_errors_that_cannot_be_made_again_reach_other_hooks_as_a_plain_exception():
    class Picky(Exception):
        def __new__(cls, needed):
            return super().__new__(cls, needed)

    bare = g3_debug._without_text(Picky, None)
    assert type(bare) is Exception and str(bare) == "Picky"


def test_an_error_during_a_write_does_not_block_the_thread(make, place, monkeypatch, python_hooks, capfd):
    """The garbage collector may run a failing __del__ while this thread holds the lock of debug.log."""
    mode = make()
    mode.start()
    mode.switch(True)
    append, broken = mode._append, [Broken()]

    def with_collector(line):
        broken.clear()
        return append(line)

    monkeypatch.setattr(mode, "_append", with_collector)
    thread = threading.Thread(target=mode.write, args=("note",), daemon=True)
    thread.start()
    thread.join(10)
    assert not thread.is_alive()
    assert [entry["kind"] for entry in lines(place / "debug.log")] == ["error", "note"]


@pytest.mark.parametrize("on", [False, True])
def test_a_process_that_dies_shows_no_text(place, on):
    if on:
        (place / "debug.json").write_text('{"on": true, "until": null}')
    code = ("import importlib.util, sys, threading; from pathlib import Path\n"
            "spec = importlib.util.spec_from_file_location('g3_debug', sys.argv[1])\n"
            "g3_debug = sys.modules['g3_debug'] = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(g3_debug)\n"
            "g3_debug.configure(Path(sys.argv[2]), records='x'); g3_debug.start()\n"
            "def fail(text=sys.argv[3]): raise RuntimeError(text)\n"
            "class Late:\n"
            "    def __del__(self, fail=fail): fail()\n"
            "late = Late()\n"
            "thread = threading.Thread(target=fail); thread.start(); thread.join()\n"
            "fail()\n")
    done = subprocess.run([sys.executable, "-I", "-c", code, g3_debug.__file__, str(place), SECRET],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 1, done.stderr  # not a crash of Python itself
    assert re.findall(r"uncaught error \((\S+)\): RuntimeError\n", done.stderr) == [NAMES[0], NAMES[2], NAMES[1]]
    assert SECRET not in done.stdout + done.stderr
    log = place / "debug.log"
    assert log.exists() is on
    if on:
        entries = [entry for entry in lines(log) if entry["kind"] == "error"]
        assert [entry["logger"] for entry in entries] == [NAMES[0], NAMES[2]]  # too late for the third one
        assert all(SECRET in entry["text"] for entry in entries)


# ---------------------------------------------------------------- helper


def test_drop_ended_never_removes_what_waits_or_runs(clock):
    now = clock.mono
    items = {"old": now - 286, "limit": now - 285, "young": now - 284, "runs": None}
    as_dict = dict(items)
    assert g3_debug.drop_ended(as_dict, lambda end: end, 285.0) == 2 and list(as_dict) == ["young", "runs"]
    for kind in (list, lambda values: deque(values, maxlen=10)):
        rows = kind(items.items())
        same = rows
        assert g3_debug.drop_ended(rows, lambda row: row[1], 285.0) == 2
        assert rows is same and [name for name, _ in rows] == ["young", "runs"]
        assert g3_debug.drop_ended(rows, lambda row: row[1], 285.0) == 0


# ---------------------------------------------------------------- routes


def client_for(place, authorize=lambda request: None, **kwargs):
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    g3_debug.configure(place, records="sender (IP address), time", **kwargs)
    app = fastapi.FastAPI()
    g3_debug.add_debug_routes(app, authorize=authorize)
    return testclient.TestClient(app, raise_server_exceptions=False)


def test_routes_show_and_switch(place, clock):
    client = client_for(place)
    off = {"on": False, "until": None, "records": "sender (IP address), time"}
    on = {**off, "on": True, "until": 1_800_003_600}
    answer = client.get("/api/admin/debug")
    assert answer.status_code == 200 and answer.json() == off and answer.headers["cache-control"] == "no-store"
    assert client.put("/api/admin/debug", json={"on": True}).json() == on
    assert g3_debug.is_on() and g3_debug.write("note", x=1)
    assert client.get("/api/admin/debug").json() == on
    assert client.put("/api/admin/debug", json={"on": True, "hours": 24}).json()["until"] == 1_800_086_400
    assert client.put("/api/admin/debug", json={"on": True, "hours": None}).json() == {**on, "until": None}
    assert client.put("/api/admin/debug", json={"on": False}).json() == off
    assert not g3_debug.is_on() and names(place) == []


@pytest.mark.parametrize("body", ["", "x", "[]", "null", "{}", '{"hours": 1}', '{"on": 1}', '{"on": "true"}',
                                  '{"on": true, "hours": 2}', '{"on": true, "hours": true}', '{"on": true, "until": 5}',
                                  '{"on": true, "hour": 24}', "[" * 100_000, "\xff"],
                         ids=lambda body: body[:40] or "empty")
def test_routes_refuse_other_bodies(place, body):
    client = client_for(place)
    answer = client.put("/api/admin/debug", content=body.encode("latin-1"))
    assert answer.status_code == 422 and "8, 24 or null" in answer.json()["detail"]
    assert not g3_debug.is_on() and names(place) == []


@pytest.mark.parametrize("wait", [False, True])
def test_routes_ask_the_admin_gate_first(place, wait):
    from starlette.exceptions import HTTPException

    def deny(request):
        raise HTTPException(401, "Authentication required.")

    async def deny_async(request):
        deny(request)

    client = client_for(place, authorize=deny_async if wait else deny)
    assert client.get("/api/admin/debug").status_code == 401
    assert client.put("/api/admin/debug", json={"on": True}).status_code == 401
    assert client.put("/api/admin/debug", content="x").status_code == 401
    assert not g3_debug.is_on() and names(place) == []


def test_routes_report_a_failure(place):
    (place / "file").write_text("x")
    client = client_for(place / "file" / "data")
    answer = client.put("/api/admin/debug", json={"on": True})
    assert answer.status_code == 500 and "debug.json could not be written" in answer.json()["detail"]


def test_cleanup_functions_may_wait_for_the_event_loop(place):
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    done = []

    async def clean(age):
        done.append(age)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        loop = asyncio.get_running_loop()
        g3_debug.configure(place, records="x", prune=[
            lambda age: asyncio.run_coroutine_threadsafe(clean(age), loop).result(10)])
        await asyncio.to_thread(g3_debug.start)
        yield
        await asyncio.to_thread(g3_debug.stop)

    app = fastapi.FastAPI(lifespan=lifespan)
    g3_debug.add_debug_routes(app, authorize=lambda request: None)
    with testclient.TestClient(app) as client:
        assert done == [285.0]
        assert client.put("/api/admin/debug", json={"on": False}).status_code == 200
        assert done == [285.0, 285.0]


def test_without_configure_it_is_off():
    assert g3_debug.is_on() is False and g3_debug.write("x", y=1) is False
    g3_debug.stop()
    with pytest.raises(RuntimeError):
        g3_debug.start()


def test_only_the_standard_library_is_imported():
    code = ("import sys, importlib.util; sys.modules['starlette'] = None; "
            "spec = importlib.util.spec_from_file_location('g3_debug', sys.argv[1]); before = set(sys.modules); "
            "module = importlib.util.module_from_spec(spec); sys.modules['g3_debug'] = module; "
            "spec.loader.exec_module(module); assert module.is_on() is False; "
            "print({n.split('.')[0] for n in set(sys.modules) - before} - set(sys.stdlib_module_names) - {'g3_debug'})")
    done = subprocess.run([sys.executable, "-I", "-c", code, g3_debug.__file__], capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "set()", done.stderr


# ---------------------------------------------------------------- real uvicorn, HTTP and HTTPS


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as sock:
        return sock.getsockname()[1]


@contextlib.contextmanager
def service(folder: Path, monkeypatch, tls: bool):
    """The app of a service, started the way the services do it. Yields (http, https, uvicorn server)."""
    fastapi = pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    port, tls_port = free_port(), free_port()

    @contextlib.asynccontextmanager
    async def lifespan(app):
        g3_debug.start()
        yield
        g3_debug.stop()

    app = fastapi.FastAPI(lifespan=lifespan)
    g3_debug.configure(folder, records="x")
    g3_debug.add_debug_routes(app, authorize=lambda request: None)

    @app.get("/hello")
    async def hello():
        return "hello"

    @app.get("/fail")
    async def failing():
        fail(SECRET)

    if tls:
        pytest.importorskip("cryptography")
        try:
            g3_tls = _import("g3_tls")
        except ModuleNotFoundError:
            pytest.skip("this service has no g3_tls.py")
        monkeypatch.setenv("G3_TLS_ENABLED", "true")
        monkeypatch.setenv("G3_TLS_PORT", str(tls_port))
        server = g3_tls.build_server(app, service="test", host="127.0.0.1", port=port, tls_dir=folder / "tls",
                                     access_log=False)
    else:
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "the server did not start"
            time.sleep(0.02)
        yield f"http://127.0.0.1:{port}", f"https://127.0.0.1:{tls_port}", server
    finally:
        server.should_exit = True
        thread.join(20)
        assert not thread.is_alive()


def wait_for(condition) -> bool:
    deadline = time.monotonic() + 10
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def paths(folder: Path) -> list[str]:
    return [entry["path"] for entry in lines(folder / "debug.log") if entry["kind"] == "access"]


def test_access_lines_of_both_ports_only_with_debug_and_only_in_the_file(place, monkeypatch, capfd):
    httpx = pytest.importorskip("httpx")
    with service(place, monkeypatch, tls=True) as (http, https, _):
        trust = ssl.create_default_context(cafile=str(place / "tls" / "ca.pem"))

        def get(path: str) -> None:
            assert httpx.get(http + path, trust_env=False).text == '"hello"'
            assert httpx.get(https + path, trust_env=False, verify=trust).text == '"hello"'

        get("/hello?off")
        assert not (place / "debug.log").exists()
        assert httpx.put(http + "/api/admin/debug", json={"on": True}, trust_env=False).status_code == 200
        get("/hello?key=" + SECRET.replace(" ", "+"))
        assert wait_for(lambda: paths(place).count("/hello") == 2)
        entry = next(e for e in lines(place / "debug.log") if e["kind"] == "access" and e["path"] == "/hello")
        assert entry["client"].startswith("127.0.0.1:") and entry["method"] == "GET" and entry["status"] == 200
        assert "key=" not in (place / "debug.log").read_text(encoding="utf-8")
        # What uvicorn does when g3_tls opens the HTTPS port again after a fault: our lines come back by themselves.
        logging.getLogger("uvicorn.access").handlers = []
        assert wait_for(lambda: logging.getLogger("uvicorn.access").handlers)
        get("/hello")
        assert wait_for(lambda: paths(place).count("/hello") == 4)
        with httpx.Client(trust_env=False) as kept_open:  # its connection still knows the access log
            kept_open.get(http + "/hello")
            assert kept_open.put(http + "/api/admin/debug", json={"on": False}).json()["on"] is False
            kept_open.get(http + "/hello")
        get("/hello")
        time.sleep(1.2)
        assert not (place / "debug.log").exists() and not (place / "debug.json").exists()
        assert (place / "tls").is_dir()
    out = capfd.readouterr()
    assert "Uvicorn running on" in out.err and "HTTPS on https://" in out.err  # start lines stay
    assert "/hello" not in out.out + out.err and "GET" not in out.out + out.err


def test_debug_that_was_on_before_the_start_records_both_ports(place, monkeypatch):
    httpx = pytest.importorskip("httpx")
    (place / "debug.json").write_text('{"on": true, "until": null}')
    with service(place, monkeypatch, tls=True) as (http, https, _):
        assert wait_for(lambda: logging.getLogger("uvicorn.access").handlers)
        httpx.get(http + "/hello", trust_env=False)
        httpx.get(https + "/hello", trust_env=False, verify=False)
        assert wait_for(lambda: (place / "debug.log").exists() and paths(place) == ["/hello"] * 2)
    assert (place / "debug.log").exists()  # still on after the stop


def test_an_error_in_a_route_reaches_the_normal_log_without_its_text(place, monkeypatch, capfd):
    httpx = pytest.importorskip("httpx")
    with service(place, monkeypatch, tls=False) as (http, _, _):
        time.sleep(1.2)  # uvicorn set up its handlers before the lifespan; one round is enough in any case
        assert httpx.get(http + "/fail", trust_env=False).status_code == 500
        httpx.put(http + "/api/admin/debug", json={"on": True}, trust_env=False)
        assert httpx.get(http + "/fail", trust_env=False).status_code == 500
        assert wait_for(lambda: any(e["kind"] == "error" for e in lines(place / "debug.log")))
        assert SECRET in next(e for e in lines(place / "debug.log") if e["kind"] == "error")["text"]
    out = capfd.readouterr()
    assert out.err.count("Exception in ASGI application") == 2 and "in fail" in out.err
    assert SECRET not in out.out + out.err
