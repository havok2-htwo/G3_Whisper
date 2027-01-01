import io
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator, Optional

import numpy as np
import soundfile as sf
from fastapi import HTTPException

from . import g3_debug


def _normalize_audio_data(audio_data: np.ndarray) -> np.ndarray:
    audio_data = np.asarray(audio_data, dtype=np.float32)
    if audio_data.size == 0:
        return audio_data

    # Preserve the physical amplitude. ReDimNet quality gates need meaningful
    # RMS and clipping ratios; peak-normalizing every upload would amplify quiet
    # noise and make all recordings look equally loud. Integer PCM and ffmpeg's
    # s16le output are already scaled to the conventional [-1, 1] range.
    min_val = float(np.min(audio_data))
    max_val = float(np.max(audio_data))
    if not np.isfinite(min_val) or not np.isfinite(max_val):
        raise HTTPException(status_code=400, detail="Audiodatei enthaelt ungueltige Sample-Werte.")
    return audio_data


# libsamplerate (pybind11) holds the GIL for the whole call: a one-shot resample
# of a two-hour upload freezes the event loop and every live request for about a
# minute, and even long chunks stall every other GIL acquisition until the chunk
# ends. Uploads that need resampling therefore go through ffmpeg (own process,
# no GIL); this streaming fallback with very short chunks only serves hosts
# without ffmpeg and produces output bit-identical to the one-shot call.
RESAMPLE_CHUNK_SECONDS = 0.2
RESAMPLE_CONVERTER = "sinc_best"


def _resample_in_chunks(audio_data: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    import samplerate as src

    ratio = target_rate / source_rate
    samples = np.ascontiguousarray(audio_data, dtype=np.float32)
    expected_length = int(round(len(samples) * ratio))
    resampler = src.Resampler(RESAMPLE_CONVERTER, channels=1)
    chunk_frames = max(1, int(RESAMPLE_CHUNK_SECONDS * source_rate))
    parts = []
    for start in range(0, len(samples), chunk_frames):
        parts.append(resampler.process(samples[start : start + chunk_frames], ratio, end_of_input=False))
    # The streaming API withholds the filter's tail; a short zero flush returns
    # it so the result covers the recording exactly like the one-shot call.
    parts.append(resampler.process(np.zeros(4096, dtype=np.float32), ratio, end_of_input=True))
    resampled = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    return np.asarray(resampled[:expected_length], dtype=np.float32)


INPUT_PREFIX = "genesis-whisper-input-"
# The names tempfile makes from the prefix and _safe_temp_suffix, nothing else.
_INPUT_NAME = re.compile(re.escape(INPUT_PREFIX) + r"[a-z0-9_]{8}\.\w{1,10}")
# The copies this process is working with.
_active_inputs: set[str] = set()
_active_inputs_lock = threading.Lock()


def remove_orphaned_inputs() -> int:
    """Delete the upload copies (_seekable_ffmpeg_input) a killed process left in the temp directory. Runs at the start
    and every 10 s (g3_debug, always): after a quick restart such a copy is still too young for the first round.

    Only files of this service with exactly such a name, of the same user and older than 285 s, never one that this
    process is converting; links are left alone. The age protects the copies of another running instance."""

    removed = 0
    oldest = time.time() - g3_debug.MAX_AGE_S
    try:
        with os.scandir(tempfile.gettempdir()) as entries:
            names = [entry.path for entry in entries if _INPUT_NAME.fullmatch(entry.name)]
    except OSError:
        return 0
    with _active_inputs_lock:
        names = [path for path in names if path not in _active_inputs]
    for path in names:
        try:
            info = os.lstat(path)
            if not stat.S_ISREG(info.st_mode) or info.st_mtime > oldest:
                continue
            if hasattr(os, "getuid") and info.st_uid != os.getuid():
                continue
            os.unlink(path)
            removed += 1
        except OSError:
            continue
    return removed


def _safe_temp_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if 1 < len(suffix) <= 11 and suffix[1:].isalnum():
        return suffix
    return ".bin"


@contextmanager
def _seekable_ffmpeg_input(audio_file: BinaryIO, filename: str) -> Iterator[str]:
    """Copy an upload to a named file so container demuxers can seek in it.

    FastAPI's UploadFile is seekable to Python, but rolled temporary files cannot
    reliably be reopened by ffmpeg on Windows.  A named, closed temporary copy is
    portable and fixes MP4/M4A/MOV files whose metadata is stored after the media.
    """

    temp_path: Optional[str] = None
    try:
        try:
            audio_file.seek(0, os.SEEK_SET)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=INPUT_PREFIX,
                suffix=_safe_temp_suffix(filename),
                delete=False,
            ) as temp_file:
                temp_path = temp_file.name
                with _active_inputs_lock:
                    _active_inputs.add(temp_path)
                shutil.copyfileobj(audio_file, temp_file, length=1024 * 1024)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Konnte Upload '{filename}' nicht fuer ffmpeg vorbereiten: {exc}",
            ) from exc

        yield temp_path
    finally:
        if temp_path:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
            except OSError:
                # A failed cleanup must not discard an otherwise valid
                # transcription result. remove_orphaned_inputs tries again.
                pass
            with _active_inputs_lock:
                _active_inputs.discard(temp_path)


def _decode_audio_with_ffmpeg(
    audio_file: BinaryIO,
    filename: str,
    target_sample_rate: int,
) -> np.ndarray:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Dateiformat von '{filename}' wird von SoundFile nicht erkannt und ffmpeg ist nicht verfuegbar."
            ),
        )

    with _seekable_ffmpeg_input(audio_file, filename) as input_path:
        process = subprocess.run(
            [
                ffmpeg_path,
                "-nostdin",
                "-v",
                "error",
                "-i",
                input_path,
                "-map",
                "0:a:0",
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                str(target_sample_rate),
                "pipe:1",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        return_code = process.returncode
        pcm_bytes = process.stdout
        error_text = process.stderr.decode("utf-8", errors="replace").strip()
        error_text = error_text.replace(input_path, filename).replace(input_path.replace("\\", "/"), filename)
        del process

    if return_code != 0 or not pcm_bytes:
        error_text = error_text or "Unbekannter ffmpeg-Fehler."
        raise HTTPException(status_code=400, detail=f"ffmpeg konnte '{filename}' nicht dekodieren: {error_text}")

    # Convert once and scale in place. This avoids another full-size float array
    # for long recordings.
    audio_data = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    del pcm_bytes
    audio_data /= 32768.0
    if audio_data.size == 0:
        raise HTTPException(status_code=400, detail=f"ffmpeg lieferte keine Audiodaten fuer '{filename}'.")
    return _normalize_audio_data(audio_data)


def load_audio_file(audio_file: BinaryIO, filename: str, target_sample_rate: int = 16000) -> np.ndarray:
    if target_sample_rate <= 0:
        raise ValueError("target_sample_rate muss groesser als 0 sein.")

    try:
        audio_file.seek(0, os.SEEK_SET)
        with sf.SoundFile(audio_file) as sound:
            samplerate = sound.samplerate
            # Resampling belongs in ffmpeg's own process (see RESAMPLE_CHUNK_SECONDS);
            # it is also far faster than libsamplerate's sinc_best on long files.
            resample_with_ffmpeg = samplerate != target_sample_rate and bool(shutil.which("ffmpeg"))
            audio_data = None if resample_with_ffmpeg else sound.read(dtype="float32")
    except Exception:
        return _decode_audio_with_ffmpeg(audio_file, filename, target_sample_rate)

    if resample_with_ffmpeg:
        return _decode_audio_with_ffmpeg(audio_file, filename, target_sample_rate)

    if audio_data.ndim > 1:
        audio_data = np.mean(audio_data, axis=1)

    if samplerate != target_sample_rate:
        try:
            audio_data = _resample_in_chunks(audio_data, samplerate, target_sample_rate)
        except ImportError as exc:
            raise HTTPException(
                status_code=400,
                detail="Audio hat falsche Samplerate. Bitte 'samplerate' (`pip install samplerate`) installieren.",
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Fehler beim Resampling: {exc}") from exc

    audio_data = np.asarray(audio_data, dtype=np.float32)
    if audio_data.size == 0:
        raise HTTPException(status_code=400, detail=f"Audiodatei '{filename}' enthaelt keine Audiodaten.")
    return _normalize_audio_data(audio_data)


def samples_as_they_are(audio_file: BinaryIO, sample_rate: int = 16000) -> Optional[int]:
    """The number of samples when ``load_audio_file`` takes them straight from the file (no resampler, no ffmpeg) and the
    format can carry a piece cut from a longer recording (MP3 and Vorbis cannot: every piece would begin with the
    encoder's own start), else None."""

    try:
        audio_file.seek(0, os.SEEK_SET)
        with sf.SoundFile(audio_file) as sound:
            fits = sound.format in ("WAV", "WAVEX", "FLAC") or (sound.format, sound.subtype) == ("OGG", "OPUS")
            return sound.frames if fits and sound.samplerate == sample_rate else None
    except Exception:
        return None


def load_audio_bytes(audio_bytes: bytes, filename: str, target_sample_rate: int = 16000) -> np.ndarray:
    return load_audio_file(io.BytesIO(audio_bytes), filename, target_sample_rate)


def get_audio_duration_seconds(audio_data: Optional[np.ndarray], sample_rate: int = 16000) -> float:
    if audio_data is None or len(audio_data) == 0:
        return 0.0
    return len(audio_data) / float(sample_rate)
