"""Who speaks where inside ONE piece of voice input (``speaker_turns`` in mode ``transcript_embedding``).

Voice input is cut at pauses. Somebody who talks in between without a pause sits in the same piece, and one voice
print for the whole piece gives their words the user's name. ``voice_parts`` finds such parts, coarse first and fine
only where the voice deviates:

1. ``look``: 1.5 s windows every 0.75 s, each against the known voice the piece fits best. All close to it, and none
   closer to another one we know: the piece is that voice's. All far from it: somebody else's. In both cases nothing
   more is computed.
2. Otherwise ``look`` names the frames to listen to closely (around a window in between, and at a change from close to
   far). Only there 0.75 s windows every 0.25 s are embedded, and ``split`` decides every 20 ms frame.

The contract is the one of a live meeting section (``genesis_whisper_server_speaker_turns``): the service keeps
nothing, the client sends the voices of its conversation as ``known_speakers`` ({id, vector, weight}) and gets turns
{start_ms, end_ms, text, speaker_ref, cos, vector, support_s}, ``speaker_ref`` = one of its ids or ``new:k``. Each
voice is ONE vector: how it sounds in this conversation, or its profile until it has been heard. Whether a voice has
a profile makes no difference here. Pure numpy; windows come in embedded.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .genesis_whisper_server_local_diarization import GRID_S, Windows, unit, viterbi


# name -> (length s, hop s): COARSE for every piece, FINE only where ``look`` asks for it.
COARSE, FINE = "w15", "w075"
PART_WINDOW_SCALES: Dict[str, tuple[float, float]] = {COARSE: (1.5, 0.75), FINE: (0.75, 0.25)}
PART_MIN_SPEECH = 0.5  # a window with less speech than this tells nothing about the voice
WHOLE = "whole"  # the print of the whole piece (3 s windows), as ``embedding`` returns it

DEFAULT_PARAMS: Dict[str, Any] = dict(
    near=0.40, far=0.60,                            # 1 - cos of a coarse window: surely this voice / surely not
    floor={WHOLE: 0.45, COARSE: 0.41, FINE: 0.34},  # below this cosine nobody we know is speaking
    same={COARSE: 0.65, FINE: 0.55},                # two new parts this similar are one voice
    core=0.5, temp=0.10, penalty=3.0,               # middle of a window that counts, Viterbi scale and change penalty
)


def _frames(windows: Sequence[np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
    return (np.clip(np.round(windows[0] / GRID_S).astype(int), 0, n),
            np.clip(np.round(windows[1] / GRID_S).astype(int), 0, n))


def _covered(windows: Sequence[np.ndarray], mask: np.ndarray) -> np.ndarray:
    """Share of every window that lies in ``mask``."""

    a, b = _frames(windows, len(mask))
    c = np.concatenate([[0], np.cumsum(mask)])
    return (c[b] - c[a]) / np.maximum(1, b - a)


def touching(starts_s: np.ndarray, length_s: float, frames: np.ndarray) -> np.ndarray:
    """Which windows of ``length_s`` at ``starts_s`` touch one of the ``frames`` (bool per frame)."""

    return _covered((starts_s, starts_s + length_s), frames) > 0


def look(n: int, coarse: Windows, voice: np.ndarray, others: np.ndarray,
         p: Mapping[str, Any] = DEFAULT_PARAMS) -> Any:
    """True: the whole piece is ``voice``'s; False: none of it is; else the frames to listen to closely."""

    cos = coarse[2] @ voice
    own = (1.0 - cos <= p["near"]) & ((coarse[2] @ others.T).max(1, initial=-1.0) <= cos)
    other = 1.0 - cos >= p["far"]
    if own.all():
        return True
    if other.all():
        return False
    a, b = _frames(coarse, n)
    close = np.zeros(n, bool)
    for i in range(len(cos)):
        if not own[i] and not other[i]:
            close[a[i]:b[i]] = True
        elif i and ((own[i] and other[i - 1]) or (other[i] and own[i - 1])):
            close[a[i - 1]:b[i]] = True
    return close


def split(n: int, windows: Mapping[str, Windows], voice: np.ndarray, others: np.ndarray,
          p: Mapping[str, Any] = DEFAULT_PARAMS) -> np.ndarray:
    """One bool per frame: spoken by ``voice``. ``others``: every other voice we know (N x 192)."""

    total, count = np.zeros(n), np.zeros(n)
    for name, (starts, ends, X) in windows.items():
        value = X @ voice - np.maximum(p["floor"][name], (X @ others.T).max(1, initial=-1.0))
        a, b = _frames((starts, ends), n)
        mid, half = (a + b) // 2, np.maximum(1, ((b - a) * p["core"]).astype(int) // 2)
        for i in range(len(value)):
            span = slice(max(0, mid[i] - half[i]), mid[i] + half[i])
            total[span] += value[i]
            count[span] += 1
    has = np.flatnonzero(count)  # frames outside every core (pauses, both ends) go by the cores next to them
    z = np.clip(np.interp(np.arange(n), has, total[has] / count[has]) / p["temp"], -6, 6)
    return viterbi(np.stack([z / 2, -z / 2], 1).astype(np.float32), p["penalty"], np.zeros(n, bool)) == 0


def _print_of(windows: Mapping[str, Windows], mask: np.ndarray) -> tuple[Optional[np.ndarray], str]:
    """(mean vector, scale) of the longest windows inside ``mask``; (None, "") when none fits."""

    for name in (COARSE, FINE):
        X = windows[name][2][_covered(windows[name], mask) >= 0.95]
        if len(X):
            return unit(X.mean(0)), name
    return None, ""


def voice_parts(sm: np.ndarray, coarse: Windows, listen_closely: Callable[[np.ndarray], Windows], whole: np.ndarray,
                known: Sequence[Mapping[str, Any]], params: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    """The turns of one piece, without text, in time order; a piece with one voice is one turn.

    ``sm``: speech mask on the 20 ms grid; ``coarse``: the COARSE windows of the piece; ``listen_closely(frames)``:
    the FINE windows that touch these frames (asked for at most once); ``whole``: the print of the whole piece;
    ``known``: [{id, vector}] as ``parse_speaker_turns_request`` returns them. A part too short for a window of its
    own keeps its ``speaker_ref`` (``new:k`` when it is not the piece's main voice) and has no ``vector``."""

    p = dict(DEFAULT_PARAMS, **(params or {}))
    n, spoken = len(sm), np.flatnonzero(sm)
    C = np.stack([k["vector"] for k in known]).astype(np.float32) if known else np.zeros((0, len(whole)), np.float32)
    new: List[Optional[np.ndarray]] = []

    def turn(a: int, b: int, ref: str, vector: Optional[np.ndarray], centre: Optional[np.ndarray]) -> Dict[str, Any]:
        inside = spoken[(spoken >= a) & (spoken < b)]
        if len(inside):
            a, b = int(inside[0]), int(inside[-1]) + 1
        return dict(start_ms=int(round(a * GRID_S * 1000)), end_ms=int(round(b * GRID_S * 1000)), text="",
                    speaker_ref=ref, cos=None if vector is None else round(float(vector @ centre), 3), vector=vector,
                    support_s=round(len(inside) * GRID_S, 2))

    def somebody_else(a: int, b: int, vector: Optional[np.ndarray], scale: str) -> Dict[str, Any]:
        """A turn of anyone but the piece's main voice: another one we know, or a new one."""

        if vector is not None:
            cos = C @ vector
            if main is not None:
                cos[main] = -1.0
            if len(cos) and cos.max() >= p["floor"][scale]:
                j = int(np.argmax(cos))
                return turn(a, b, str(known[j]["id"]), vector, C[j])
            for k, heard in enumerate(new):
                if heard is not None and float(heard @ vector) >= p["same"][scale]:
                    return turn(a, b, f"new:{k + 1}", vector, heard)
        new.append(vector)
        return turn(a, b, f"new:{len(new)}", vector, vector)

    main = int(np.argmax(C @ whole)) if len(C) else None
    if main is None:
        return [somebody_else(0, n, whole, WHOLE)]
    voice, others, name = C[main], np.delete(C, main, 0), str(known[main]["id"])
    windows = {COARSE: coarse}
    own = look(n, coarse, voice, others, p) if len(coarse[2]) else bool(whole @ voice >= p["floor"][WHOLE])
    if not isinstance(own, bool):
        windows[FINE] = listen_closely(own)
        own = split(n, windows, voice, others, p)
        if own.all() or not own.any():
            own = bool(own[0])
    if isinstance(own, bool):
        return [turn(0, n, name, whole, voice) if own else somebody_else(0, n, whole, WHOLE)]
    turns = []
    edges = [0, *(np.flatnonzero(own[1:] != own[:-1]) + 1).tolist(), n]
    for a, b in zip(edges, edges[1:]):
        mask = np.zeros(n, bool)
        mask[a:b] = True
        vector, scale = _print_of(windows, mask)
        turns.append(turn(a, b, name, vector, voice) if own[a] else somebody_else(a, b, vector, scale))
    return turns


__all__ = ["COARSE", "DEFAULT_PARAMS", "FINE", "PART_MIN_SPEECH", "PART_WINDOW_SCALES", "look", "split", "touching",
           "voice_parts"]
