# G3_WHISPER

**Repository:** [https://github.com/havok2-htwo/G3_Whisper](https://github.com/havok2-htwo/G3_Whisper)

## Purpose

`G3_WHISPER` is a local transcription server based on FastAPI + React/Vite.
It provides a simple upload API for audio and video files, features a protected admin dashboard, and currently supports three local ASR paths:

- Whisper models via Hugging Face `transformers`
- `CohereLabs/cohere-transcribe-2.0` (Cohere Transcribe 2.0, default on first start: 2B, Apache 2.0, not gated, its
  own language detection; native in `transformers` >= 5.27, which needs Python >= 3.11; see "Cohere Transcribe 2.0" below)
- `istupakov/parakeet-tdt-0.6b-v3-onnx` (NVIDIA Parakeet TDT 0.6B v3 as ONNX, run through `onnx-asr`; see "Parakeet (ONNX)" below)

The predecessor `CohereLabs/cohere-transcribe-03-2026` and the Whisper language detector that only served it were
removed; "Cohere Transcribe 2.0" below holds the comparison behind that, [CHANGELOG.md](x:/dev/G3_WHISPER/docs/CHANGELOG.md)
the way back.

Voice vectors are generated exclusively with the pinned, open-weight ReDimNet2-B6 LM
`vb2+vox2+cnc2_v0` model and are always L2-normalized 192-dimensional vectors.
None of the ASR models above is gated. For gated Hugging Face repositories, the runtime loader can use the saved admin-setting token or `HUGGINGFACE_TOKEN` / `HF_TOKEN`.

This file acts as the central functional and technical reference for this repository. If the code and the README diverge, the following rule applies: The README must be updated in the same work step until it accurately reflects the current state again.

Endpoint-level request/response details live in [API_DOCUMENTATION.md](x:/dev/G3_WHISPER/docs/API_DOCUMENTATION.md). The handoff specification for updating applications from legacy 512-D profiles to the current API v2/ReDimNet2 192-D contract lives in [CLIENT_MIGRATION_192D.md](x:/dev/G3_WHISPER/docs/CLIENT_MIGRATION_192D.md). This README remains the central operational and architectural overview.

## Maintenance Requirements

For any functional work on the project, the following applies:

1. Change code, scripts, configuration, and UI.
2. Then check whether `README.md` needs to be adapted or expanded.
3. Then update `docs/CHANGELOG.md`.

This applies even if the change seems small. The README is deliberately the "source of truth" here for humans and AI agents.

## Current Status

Active is a single local server that:

- serves the React frontend and the API over the same port
- loads local ASR models
- processes Whisper requests via an internal batch queue system
- provides settings, queue status, history, and benchmarks in the admin area
- exposes the versioned multi-mode `POST /v2/audio/process` API
- generates fixed ReDimNet2-B6 voice embeddings and, in `diarization` mode, runs the speaker separation itself
  (pyannote segmentation-3.0 network + ReDimNet2 windows + clustering, in this process; the former external G3_DIA
  service is no longer used)

Old Gradio, OpenAI, Voxtral, and side-server paths are no longer active. Such legacy code has largely been moved to [`marked_for_delete`](x:/dev/G3_WHISPER/marked_for_delete).

## Core Features

- Transcription via `POST /transcribe/`
- Versioned processing via `POST /v2/audio/process` with `embedding`, `transcript`, `transcript_embedding`, and `diarization` modes
- OpenAI-compatible routes on `GET /v1/models` and `POST /v1/audio/transcriptions`
- public landing page on `GET /` and admin SPA on `GET /admin`
- OpenAPI docs on `GET /docs` and schema export on `GET /openapi.json`
- admin dashboard protected by username/password login
- client API keys for locking down the public transcription endpoints when desired
- Model switching, Hugging Face Token input, and runtime settings in the admin panel
- Cache Manager with `missing`, `partial`, `downloading`, `ready`, and `error` states
- Batch queue for Whisper
- Benchmark in the admin panel including:
  - Runtime
  - Chunks
  - Total audio seconds
  - RTF (Real-Time Factor)
  - Peak VRAM
  - Transcript display
- Interactive v2 pipeline tester in the admin panel with drag-and-drop upload, all four
  processing modes, optional speaker count/profiles, conservative speaker refinement,
  unknown-speaker listening samples, phase timings, speaker turns, warnings, and the
  complete JSON response
- Optional voice vector generation
- ReDimNet2 profile matching and return of unknown-speaker embeddings plus optional MP3
  reference samples after diarization
- Conservative exact-pattern repetition filtering, enabled by default on every transcript-producing route and the admin benchmark
- WXC transcribe-first diarization path (default): Silero speech regions -> ~25s
  superchunks (+-250ms padding) -> ASR with full context -> MMS_FA word timestamps ->
  gated diarization speaker skeleton -> sentence-level 192D speaker verification
- Guaranteed unknown-speaker listening samples with a `quality_tier` fallback cascade
  (`clean` -> `relaxed` -> `turns_fallback`)
- Pause/VAD-based segmentation for Whisper
- Speech-only pre-filtering for the voice vector

## Architecture

### Backend

The backend now lives under [`backend`](x:/dev/G3_WHISPER/backend) as a Python package.

Core backend files:

- [backend/genesis_whisper_server.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server.py)
  - creates the FastAPI app
  - mounts API and admin routes
  - defines the lifespan startup/shutdown
  - serves the built frontend
- [backend/genesis_whisper_server_api.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_api.py)
  - legacy upload API
  - dispatch to local ASR path
  - optional voice vector generation
- [backend/genesis_whisper_server_v2.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_v2.py)
  - versioned multi-mode processing API
  - diarization orchestration, turn transcription, and unified responses
- [backend/genesis_whisper_server_diarization_engine.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_diarization_engine.py)
  - request-side driver of the diarization and the live `speaker_turns` (sliced GPU phases, warmup, capabilities)
- [backend/genesis_whisper_server_local_diarization.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_local_diarization.py)
  - the "V5-fast" batch diarization on features (clustering, Viterbi resegmentation, audits) and its payload
- [backend/genesis_whisper_server_segmentation.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_segmentation.py)
  - port of the pyannote segmentation-3.0 network (speech/overlap count per frame), checkpoint lookup
- [backend/genesis_whisper_server_speaker_turns.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_speaker_turns.py)
  - live speaker turns of one transcript section
- [backend/genesis_whisper_server_voice_parts.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_voice_parts.py)
  - who speaks where inside one piece of voice input, coarse windows first and fine ones only where the voice deviates
- [backend/genesis_whisper_server_wxc.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_wxc.py)
  - WXC transcribe-first path: batched Silero VAD, superchunk building,
    MMS_FA word alignment, sentence regrouping, iterative 192D speaker verification
- [backend/genesis_whisper_server_turn_gate.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_turn_gate.py)
  - ghost-turn gating, same-speaker re-merge, and ASR-output hygiene (CJK/prefix strip)
- [backend/genesis_whisper_server_speaker_matching.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_speaker_matching.py)
  - clean speaker-window extraction, robust embedding clouds, and one-to-one profile matching
- [backend/genesis_whisper_server_repetition.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_repetition.py)
  - exact Unicode-token repetition filtering
- [backend/genesis_whisper_server_admin.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_admin.py)
  - protected admin endpoints
  - settings, stats, queue, benchmark
- [backend/genesis_whisper_server_local_asr_engine.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_local_asr_engine.py)
  - local loading and inference for Whisper, Cohere and Parakeet (ONNX via onnx-asr)
- [backend/genesis_whisper_server_batching.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_batching.py)
  - queuing and batch processing for Whisper
- [backend/genesis_whisper_server_chunking.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_chunking.py)
  - speech segment detection
  - Whisper chunking
  - speech-only extraction for Voice ID
- [backend/genesis_whisper_server_audio.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_audio.py)
  - reading and normalizing audio/video files
- [backend/genesis_whisper_server_vid.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_vid.py)
  - the single pinned ReDimNet2-B6 embedding implementation
- [backend/genesis_whisper_server_gpu.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_gpu.py)
  - optional cross-process file lease for shared-GPU deployments
- [backend/genesis_whisper_server_auth.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_auth.py)
  - admin key storage, rotation, and header-based authentication
- [backend/genesis_whisper_server_storage.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_storage.py)
  - loading/saving settings
  - JSONL logging
- [backend/genesis_whisper_server_globals.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_globals.py)
  - central constants, model lists, runtime state
- [backend/g3_tls.py](x:/dev/G3_WHISPER/backend/g3_tls.py)
  - optional HTTPS port, its certificate, `GET /v1/tls` and `GET`/`PUT /api/admin/ports` (shared G3 module)

### Frontend

The frontend is located under [`frontend`](x:/dev/G3_WHISPER/frontend) and uses:

- React 18
- TypeScript
- Vite

The build target is [`frontend/dist`](x:/dev/G3_WHISPER/frontend/dist). This directory is served directly by FastAPI.

## Active Runtime Logic

### Versioned v2 Processing

`POST /v2/audio/process` accepts `multipart/form-data` with an audio/video `file` and a
JSON string in the `request` part. The JSON always uses `schema_version: "2.0"` and one
of four modes:

- `embedding`: one L2-normalized ReDimNet2 192-D embedding, without ASR or diarization
- `transcript`: one cleaned transcript, without diarization
- `transcript_embedding`: the transcript plus one recording-level ReDimNet2 embedding, without diarization; if no suitable embedding window exists, the transcript is still returned with `status: partial`, `embedding: null`, and a warning
- `diarization`: speaker separation (in this process), ASR per exclusive speaker turn, ReDimNet2 profile matching, and unknown-speaker embeddings

Only `diarization` runs the speaker separation. The other three modes do not pay for it.
The separation uses the pyannote segmentation-3.0 network only for the per-frame
speech/overlap count; speaker identity comes from ReDimNet2 windows. Public voice vectors
use only ReDimNet2.

The authenticated admin SPA can call this route with its existing same-origin session.
Machine clients send `Authorization: Bearer <key>` or `X-API-Key: <key>` whenever client keys are configured. If the
tester explicitly supplies an API key, that key is validated normally and an invalid key
is not hidden by the admin session.

In `diarization` mode, clients may provide an exact `expected_speakers` value from `1` to
`64` and zero or more known profiles. Every profile has a unique application-level `id`
and one or more 192-D ReDimNet2 vectors. Vectors must contain only finite values and have
a non-zero norm; dimensions such as the former 512-D vectors or the former diarization-internal 256-D
vectors are rejected with HTTP 422. If `expected_speakers` is omitted, the diarization selects
the speaker count automatically; supplied known profiles set only the lower bound. Known
profiles are expected to represent speakers that are present in the recording.

Two independent, optional diarization result enhancements are available. `speaker_refinement`
accepts `off` (the default), `shadow`, or `conservative` and uses the already-computed
ReDimNet2 windows to detect high-confidence whole-turn label mistakes before ASR. The
default only disables this additional correction pass; the diarization itself still runs normally.
`unknown_speaker_audio` is a boolean with default `false`. When enabled, it adds a short
MP3 listening reference to eligible unknown and unresolved speakers. It does not enable,
disable, or otherwise alter the diarization or speaker refinement.

The result retains both the assigned application `speaker_id` and the original
`diarization_speaker_id`, millisecond timecodes, speaker kind, text, and overlap flag. If
refinement was requested, `refined_diarization_speaker_id` records the effective diarization label
while the original field remains unchanged. Refinement diagnostics report proposals,
applied turns, moved duration, evidence, runtime, truncation, and any rollback reason.
Unknown speakers return a robust prototype plus at most 63 diverse time-coded
representatives, for a deterministic maximum of 64 vectors per speaker. Weak or
ambiguous evidence is not forced into a known identity and is reported through
unresolved profile IDs, assignment/quality information, and warnings.

Requested listening references are returned as raw base64-encoded `audio/mpeg` data in
the corresponding `unknown_speakers` or `unresolved_speakers` item. Each reference is at
most 30 seconds and concatenates only source snippets of at least five contiguous seconds,
selected from central, timed, non-stitched final cloud inliers. The response also lists
the original time range and centrality of every source snippet. Known speakers never
receive this audio field. If no suitable source exists, or MP3 encoding fails, embeddings
remain available and the response carries a warning instead.

These diarization options leave Cohere transcription unchanged. No glossary, hotword, vocabulary,
prompt-biasing, or additional ASR-model behavior is introduced.

There is intentionally no embedding-model selector and no client-supplied
`embedding_space_id`. API version 2 is permanently tied to this exact ReDimNet2 model
space; changing the checkpoint later requires a new API/embedding version.

### Transcription

The native upload path is `POST /transcribe/`.

Inputs:

- `file`: Audio or video file
- `engine`: currently only `local`
- `voice_ident`: `true` or `false`

Behavior:

- If `voice_ident=false`, the request is allowed to enter the Whisper batch worker.
- If `voice_ident=true`, the request is intentionally processed serially under a GPU lock.
- If the active model is a Whisper model, audio is split into speech segments prior to batch inference.
- If the active model is Cohere or Parakeet, the request is cut into superchunks (Silero regions merged to about 25 s) and queued like any other job, so live requests can run between the chunks of a long file.
- For Cohere loads, the runtime path completes an incomplete Hugging Face snapshot first (no token needed) and only then loads the model from the finished local snapshot.
- Only the native `POST /transcribe/` route can return a `voice_vector`.
- The legacy response keys remain unchanged, but `voice_vector` now contains exactly 192 ReDimNet2 values instead of the former 512 values.

### OpenAI-Compatible Routes

The server also exposes:

- `GET /v1/models`
- `POST /v1/audio/transcriptions`

Compatibility notes:

- `GET /v1/models` lists exactly the served models (`loaded_models`, see "Served Models" below), the default model first (`"default": true`), then the compatibility alias `whisper-1` (`alias_of` = the default). `loaded` says whether a model is resident right now (false while it loads or after a failed load); a served model is listed either way. It is gated like the transcription routes. Clients store `data[0].id`, so the default stays first. Backend, languages and load state per model are on `GET /v2/capabilities` (`models`).
- `POST /v1/audio/transcriptions` routes through the same local transcription backend as `POST /transcribe/`. Its `model` field picks a served model: empty or `whisper-1` = the default model; a served model's id (any case), its short name after the `/` or its catalog label = that model. Anything else is `404` `model_not_loaded` and never loads a model (the admin switch `unknown_model_fallback` maps names that are no catalog model at all to the default).
- `response_format` currently changes the output shape (`json`, `text`, `verbose_json`).
- `language`, `prompt`, and `temperature` are accepted for client compatibility, but the current implementation does not apply them independently from the saved server settings.

### Voice Vector

The voice vector is optional.

Important rules:

- Legacy `POST /transcribe/` generates it only when `voice_ident=true`; v2 also exposes it through `embedding` and `transcript_embedding`.
- VAD removes silence, the remaining speech is split into fixed three-second windows, windows are embedded in batches, and a quality-weighted mean is L2-normalized.
- Invalid, silent, or heavily clipped windows are discarded. At least 0.5 seconds of usable input is required for a recording-level embedding; diarization speaker clouds deliberately keep their stricter two-second clean-speech requirement.
- In v2 `transcript_embedding`, ASR runs first. If no window survives the embedding checks, the request remains successful with `status: partial`, the complete transcript, `embedding: null`, and warning code `VOICE_EMBEDDING_UNAVAILABLE`. Pure `embedding` requests still fail with HTTP 422 because they have no independent result to return.
- Multi-speaker input outside `diarization` mode intentionally produces a mixed recording-level vector; no identity assignment is attempted.
- The model is lazy-loaded once, warmed once, uses FP16 on CUDA and FP32 on CPU, and is deliberately not passed through `torch.compile`.

The single public model is ReDimNet2-B6 LM `vb2+vox2+cnc2_v0`, 192-D, from the
[official MIT-licensed repository](https://github.com/PalabraAI/redimnet2). Runtime code pins release `v1.0.0`, source commit
`2a8d15f65b1dfb5d73fede2f11ee42bcccca3035`, and checkpoint SHA-256
`287365f6f485b19e65e5176554f8f7123bfa8d85185f3d2c040eab51acec9868`.
The source pin is newer than the original release tag because this release asset uses the
post-tag `agg_gnorm` configuration; the tag itself cannot instantiate this checkpoint.

### Diarization and Profile Matching

In `diarization` mode the server diarizes the decoded audio itself ("V5-fast",
`backend/genesis_whisper_server_local_diarization.py`): pyannote segmentation-3.0 gives the
speech/overlap count per 20 ms frame, Silero picks the speech windows, ReDimNet2-B6 embeds
3 s / 1.5 s windows (FP16 copy) and, only where the path is unsure, 0.75 s windows; the
windows are clustered (AHC), resegmented with a Viterbi pass and audited per local
speaker. The result has standard and exclusive speaker turns plus overlap intervals
(`models.diarization`: `{"id": "g3-whisper/seg3-redimnet2-v4", "engine": "local", ...}`).
Exclusive turns drive ASR; standard turns/overlap intervals identify regions that are
unsafe for embeddings. Every GPU phase runs in slices under the same GPU lock as ASR, so a
long recording never blocks a live request for long.

The segmentation-3.0 checkpoint (about 6 MB) is never downloaded automatically. The server
looks for the `segmentation/pytorch_model.bin` of the gated
`pyannote/speaker-diarization-community-1` (or `pytorch_model.bin` of
`pyannote/segmentation-3.0`) in the model cache (`local_model_cache_path`, else
`HF_HUB_CACHE`, else `~/.cache/huggingface/hub`), or uses the file set in
`segmentation_model_path`. Accept the license on Hugging Face and download it once, e.g.
`python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('pyannote/speaker-diarization-community-1', 'segmentation/pytorch_model.bin', cache_dir='<model cache>'))"`
with `HF_TOKEN` set. Without a usable checkpoint, diarization requests answer
`503 MODEL_UNAVAILABLE`, `/v2/capabilities` reports `diarization.configured: false` and
`speaker_turns` is not offered; every other mode keeps working.

ReDimNet embeddings per detected speaker are created only from clean speech:

- a 200 ms safety margin is removed at speaker boundaries
- overlap regions are excluded
- clean regions need at least two seconds and target three-second windows
- loudness, clipping, and invalid-sample checks reject unsafe material
- all valid candidates participate; cosine components remove mixed clusters and near-duplicate/outlier filtering stabilizes the cloud
- Hungarian matching enforces a global one-to-one relationship between known IDs and detected speaker clusters

Initial matching thresholds are cosine `0.60`, support `0.60`, and stability margin
`0.04`; speaker-cloud components start at cosine `0.45` and need a dominant component
share of `0.60`. Quality states are `ready`, `low_support`, `mixed_cluster`, and
`insufficient_clean_speech`.

A `ready` detected cluster matches a known profile under those base thresholds. A
detected cluster whose audio was flagged `low_support` or `mixed_cluster` is not
trusted for a borderline identity, but an explicitly enrolled profile that matches
it overwhelmingly (cosine `>= 0.75` **and** support `>= 0.80`) is still identified;
weaker evidence stays `unresolved`. Because support is measured per cluster window,
a genuine two-speaker blend cannot clear the support gate. The cluster keeps its
quality state in `speaker_assignments[].embedding_status` and the response adds a
`KNOWN_SPEAKER_IMPERFECT_CLUSTER` warning so the audio-quality caveat stays visible.

Optional `speaker_refinement=shadow` evaluates suspicious original exclusive diarization turns
without changing them. `conservative` can reassign a complete turn only when multiple
quality, centrality, vote, and overlap gates agree. It uses frozen speaker seeds and no
second embedding inference. The complete proposal set is applied synchronously and then
validated; speaker-count, seed, cloud-quality, timeline, or moved-duration violations roll
the whole pass back. Profile matching happens afterwards, so client-provided identities
cannot steer the correction.

Optional `unknown_speaker_audio=true` selects only timed, non-stitched final inliers with
quality at least `0.60`, ranks their contiguous source runs by prototype centrality, and
encodes up to 30 seconds as 16 kHz mono MP3 at 64 kbit/s. Every selected source run is at
least five seconds. The `audio.data` value is plain base64 without a data-URL prefix.

### WXC Transcribe-First Path (default in diarization mode)

Measured motivation: the diarization's exclusive partition cuts audio into sub-word slivers
that seq2seq ASR fills with subtitle hallucinations ("...", "Vielen Dank"),
while ~25-second speech chunks transcribe clean. The default diarization flow is
therefore transcribe-first:

1. Silero VAD (batched parallel streams, one pass per file) finds speech regions.
2. Regions merge into ~25s superchunks with a 250ms safety pad on both sides, so
   no word is ever clipped at a chunk edge.
3. The active ASR model transcribes those large chunks through the normal batch queue.
4. torchaudio `MMS_FA` (lazy-loaded, FP16 on CUDA ~0.6GB, German-capable) aligns every word to
   absolute timestamps; pad overlaps are deduplicated by gap-midpoint ownership. Cyrillic and
   Greek are romanized for it; numbers and signs get a time next to their neighbour word.
   FP16 was checked against FP32 on the 10-minute reference meeting: identical words,
   order, speaker assignment and sentences, mean deviation 0.06 ms, max 20 ms (one frame).
5. Words are assigned to speakers against the PR1-gated diarization skeleton
   (ghost turns below 150ms removed, same-speaker neighbours re-merged) and
   regrouped into sentences at the ASR punctuation.
6. An iterative ReDimNet stage verifies speakers per sentence (250ms core trim,
   purified per-speaker cores, max 3 rounds). Only clear cases are relabeled
   (`verified_from` on the segment); the rest is reported as flags.

Response additions: `result.chunking` (regions/superchunks/word counts),
`result.speaker_verification` (applied, flags, rounds, core_matrix) and
`timings_ms.vad` / `alignment` / `verification`.

Per-request opt-out: `X-G3-Pipeline: turns` restores the legacy per-turn ASR
path. If Silero finds no speech or the WXC path fails, the server falls back to
the legacy path automatically and reports `WXC_NO_SPEECH_FALLBACK` or
`WXC_FALLBACK` in `warnings`.

Unknown-speaker listening samples are guaranteed: when the strict clean-inlier
selection finds nothing (typically `mixed_cluster` speakers), a relaxed
selection and finally a raw exclusive-turn cut provide the sample. The response
field `audio.quality_tier` (`clean` | `relaxed` | `turns_fallback`) states which
tier produced it. `UNKNOWN_SPEAKER_AUDIO_UNAVAILABLE` now only appears when the
speaker has no usable audio at all.

### Transcript Repetition Filter

After chunk joining, transcript-producing paths collapse exact consecutive ASR loops to
the first original occurrence. This applies by default to `POST /transcribe/`,
`POST /v1/audio/transcriptions`, the transcript-producing v2 modes, and the admin
benchmark. Diarization filters each speaker turn independently so it never removes text
across speaker boundaries.

Matching uses Unicode NFKC normalization and case-folding and ignores whitespace and
terminal punctuation. A single word must repeat at least five times; a pattern of 2
through 32 tokens must repeat at least three times. There are no fuzzy matches, markers,
counters, or response-shape changes. Clients can disable the filter for a request with
`X-G3-Repetition-Filter: off`.

### Whisper Chunking

Whisper does not use blind pure 30s slicing.

Instead:

- first detect speech segments
- skip large silences as much as possible
- apply padding to segments
- only further subdivide into larger Whisper-compatible chunks when necessary
- apply overlap between chunks

Detection path:

- active runtime path: energy-based speech detection only
- `webrtcvad` helper code still exists in the file but is intentionally disabled for the current main path because telephone/filtered speech performed less reliably there

### Pipeline Tester and Benchmark

The admin panel first exposes the production v2 pipeline itself: drop an audio/video file,
select `embedding`, `transcript`, `transcript_embedding`, or `diarization`, and inspect
client/server runtime, every server phase, model metadata, speaker counts, time-coded turns,
warnings, and the raw response. Diarization additionally accepts `expected_speakers` and a
strictly validated JSON array of known 192-D ReDimNet2 profiles. It also exposes the
independent speaker-refinement mode and unknown-speaker-audio switch, renders refinement
diagnostics, and provides an audio player for returned listening references.

The same file can then be reused in the collapsible parallel ASR benchmark, where the number
of repetitions can be set.

The benchmark shows:

- Number of runs
- Number of chunks per run
- Total number of chunks
- Audio seconds per run
- Total audio seconds
- Total time
- Average time per run
- RTF (Real-Time Factor)
- Batch history used
- Peak VRAM
- Generated transcript

Number display in the dashboard:

- Benchmark and metric values are displayed in the frontend using the German number format.
- Example: `78,578` means `seventy-eight point five hundred seventy-eight`, not `78.578` as a thousands value.

## Active Models

The current ASR model list is maintained centrally in [backend/genesis_whisper_server_globals.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_globals.py).

Currently available:

- `CohereLabs/cohere-transcribe-2.0` (label "Cohere Transcribe 2.0 (2B)", the default)
- `istupakov/parakeet-tdt-0.6b-v3-onnx` (Parakeet TDT 0.6B v3, ONNX; label "Parakeet TDT 0.6B v3 (ONNX)")
- `openai/whisper-large-v3-turbo`
- `openai/whisper-large-v3`
- `openai/whisper-medium`
- `openai/whisper-small`
- `openai/whisper-base`
- `openai/whisper-tiny`

### Cohere Transcribe 2.0

`CohereLabs/cohere-transcribe-2.0` (Apache 2.0, not gated, 2.15B parameters, a 48-layer encoder and a small
decoder) is the default model. It loads through the native `transformers` class
`CohereAsrV2ForConditionalGeneration` (no remote code), bf16 or fp16, sdpa attention; bf16 is the default precision
(measured faster than fp16 with the same text). It knows 14 languages and has its own language detection: the prompt
slot `<|unklang|>` lets the model decide, but it does not say which language it chose.

- **Language detection:** with `auto` and `cohere_language_detection` on, 2.0 is its own detector (see "Cohere
  Language Detection" below); no second model is downloaded or loaded. On the owner's de/en meeting it agreed with
  the former whisper-base detector on all 30 s windows and was right on the 2-4 s crops where whisper-base read German
  as en/ar/zh/ko/pt.
- **Labels, not prompts:** the detected languages label clips, chunks, speakers and turns and cut long files at
  language changes, but the text is decoded with 2.0's own detection (one job, key `auto`). Prompting
  each chunk with its label translated a short English interjection of a German speaker into German; 2.0's own
  detection kept it ("Yeah, what's your point?"). Without any detection 2.0 lost a sentence at a de/en chunk boundary,
  so the language cut stays on by default. `COHERE_V2_PROMPT_DETECTED_LANGUAGE` in
  [backend/genesis_whisper_server_lid.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_lid.py) switches back to prompting.
- **Decoding:** `verbatim` mode (keeps fillers and false starts), at most 16 rows per call, the processor chunks items over
  35 s itself, `max_new_tokens` = 10 per second of the longest row + 24 (a 9 ms tail piece otherwise ran to the 512-token
  limit and stalled its whole batch).
- **CUDA graphs** (`cohere_cuda_graphs`, default on): the server decodes 2.0 greedily itself instead of calling
  `model.generate` ([backend/genesis_whisper_server_cohere_v2_graphs.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_cohere_v2_graphs.py)).
  One decoder step over static key/value buffers is recorded as a `torch.cuda.CUDAGraph` and replayed once per token;
  the encoder is a graph too for batches of up to 2 rows (larger batches run it eagerly). No `torch.compile`, Triton
  or C++ compiler is involved. Batches are padded to 1/2/4/8/16 rows and 10/20/26/35 s; all shapes are recorded when
  the model loads and pin about 0.74 GB (the load log line names graph count, memory and recording time). More than
  16 rows and any failure decode with `model.generate`. Measured on the RTX 5090 (2026-12-15, bf16, engine only):
  10 min in 16-row batches 3.1 s with `generate`, 0.99 s with graphs; five single clips of 2-30 s 3.55 s -> 0.82 s.
  About 1 in 10 texts differs from eager decoding in single words, either way. The setting (admin checkbox "Cohere
  CUDA graphs") takes effect on the next model (re)load: restart the server or change model, device, precision or
  cache path. `int8_bnb` and CPU loads always decode eager.

Measured on the RTX 5090 (2026-12-15, server, warm wall time; A = the former default
`CohereLabs/cohere-transcribe-03-2026` in fp16 with its own CUDA graphs and the whisper-base language detector, both
removed since; 2.0 = bf16 with the step graphs above and native detection; 2.0 eager = `model.generate`. Column A
and 2.0 eager were measured with the 500 ms batch wait that existed then; the wait no longer exists):

| Request | A | 2.0 | 2.0 eager |
|---|---|---|---|
| `transcript`, de/en meeting 10 min | 3.43 s | 2.80 s | 5.96 s |
| `diarization`, same | 10.47 s | 10.01 s | 14.53 s |
| `transcript`, English 5.4 min | 2.05 s | 1.72 s | 3.49 s |
| `transcript`, German 17.8 min | 5.12 s | 5.29 s | 10.9 s |
| `diarization`, same | 17.06 s | 17.08 s | 22.93 s |
| `transcript` + `speaker_turns`, 60 s live section | 0.98-1.14 s | 0.75-0.87 s | 1.84-2.64 s |
| `transcript`, 4-15 s clip | 0.57-0.63 s | 0.08-0.12 s | 0.88-1.11 s |

Several users at once (median / p95 per request, each user sends one request after the other):

| Load | A | 2.0 |
|---|---|---|
| 1 user, clips of 2-8 s | 0.59 / 0.70 s | 0.07 / 0.12 s |
| 4 users, clips of 2-8 s | 0.17 / 0.37 s | 0.07 / 0.12 s |
| 12 users, clips of 2-8 s | 0.27 / 0.78 s | 0.26 / 0.33 s |
| 12 users, clips of 2-8 s, no pause | 0.39 / 1.26 s | 0.28 / 0.34 s |
| 1 user, 60 s sections with `speaker_turns` | 1.12 / 1.25 s | 0.83 / 0.89 s |
| 4 users, same | 2.28 / 3.45 s | 2.36 / 2.98 s |
| 8 users, same | 5.35 / 6.42 s | 4.95 / 6.79 s |

A single ASR item (audio up to 60 s) takes its language label from the decoding pass itself: the step graph keeps
the logits of the 14 language tokens at the language slot, so no separate detection pass runs (it cost 83 ms per clip
and its own GPU-lock hold; 64 of 64 test clips got the same label and text either way). Longer files and
diarizations need the labels before they are cut and keep the detection pass (0.7-1.2 s of the times above).

Quality on the de/en meeting: A hallucinated an English sentence in German speech, translated an English interjection
into German and misheard names; 2.0 kept both languages and the names. On the single-language files 2.0 with and
without graphs gave the same words (99.7-100 %). Whole-card VRAM at idle after startup: 7.5 GB (A 7.7 GB, 2.0 eager 6.8 GB);
peak during these runs 10.2-12.0 GB.

This comparison is the record behind replacing 03-2026 with 2.0. The git tag
`rollback/vor-entfernung-cohere-03-2026` is the last state that contains 03-2026 and the Whisper detector.

### Cohere Language Detection

Cohere Transcribe 2.0 picks a language itself when its prompt carries `<|unklang|>`, but it does not report which
one. With an effective language `auto` (request `auto` or none, server setting `auto`) and
`cohere_language_detection` on (default), the server therefore asks the loaded model for the language before ASR: one
encoder pass plus one decoder step over its prompt up to the language slot, a softmax over the 14 language tokens
([backend/genesis_whisper_server_lid.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_lid.py)). Each window is
cut to its middle 15 s; windows are sorted by length and batched by 16.

- Clips up to 60 s get one decision. Long files are detected per Silero speech region (over 30 s in parts): the file
  majority is the prior, a piece of at least 1.5 s keeps its own language when confident (0.5 for the majority, 0.85 for
  another one), runs of shorter pieces are pooled into one window of up to 8 s, the rest take the nearest confident
  neighbour's; superchunks never mix two languages. The pieces
  are labelled with their language and the file stays one ASR job; a single-language file is chunked exactly as before.
- Diarization decides once per diarization speaker from up to 30 s of the speaker's clean windows; weak speakers take the
  confident speakers' majority. The speaker's language is the prior per turn: a turn of at least 1.5 s whose own detection
  (same batched pass) reaches 0.85 for another language is labelled with that language (mixed diarization clusters, a speaker switching
  for a sentence). WXC chunks are cut at language changes, a single-language file is chunked exactly as before.
- An explicit language always wins. Whisper detects by itself, Parakeet ignores the language: neither runs detection.
- The detected languages are labels and cut points; the text is decoded with the model's own detection (see "Labels,
  not prompts" above).
- The detector is the loaded ASR model: nothing else is downloaded, loaded or kept in VRAM. It runs under the GPU lock
  in slices of 16 windows. While Cohere 2.0 is not loaded (for example after a failed load), detection is unavailable
  and the language labels fall back to `de` (`COHERE_FALLBACK_LANGUAGE`; the text is still decoded with the model's
  own detection); a v2 response then carries `LANGUAGE_DETECTION_UNAVAILABLE` (v1 only logs it).
- With `cohere_language_detection` off, 2.0 still decodes `auto` with its own detection; results report `auto`,
  nothing is labelled and long files are not cut at language changes.
- Known limitation: the diarization text cleanup drops CJK/kana/Hangul, so `zh`/`ja`/`ko` diarization text is lossy.
  Arabic keeps its text, but its word times are spread over the ~25s chunk, so speaker changes are only approximate.

Voice embedding is not an admin-selectable ASR model. Every public embedding path uses
the fixed ReDimNet2-B6 LM checkpoint described above; it is downloaded lazily into the
configured model cache and verified against its pinned SHA-256 before use.

Note:

- The `openai/whisper-*` names are Hugging Face model IDs.
- No OpenAI Cloud API is used anymore.
- The `engine` value `openai` is no longer supported.
- There is no public embedding-model selection and no `embedding_space_id` request field.

### Parakeet (ONNX)

`istupakov/parakeet-tdt-0.6b-v3-onnx` is NVIDIA's multilingual Parakeet TDT 0.6B v3 exported to ONNX. It runs through
[onnx-asr](https://github.com/istupakov/onnx-asr) on onnxruntime, not through PyTorch; the Hugging Face snapshot is kept in the
configured model cache, like the other models.

- Requirement: `onnx-asr[gpu]` (in `requirements.txt`). On Windows the CUDA 13 / cuDNN 9 runtime DLLs come from pip's
  `nvidia-*` wheels (`nvidia-cublas`, `nvidia-cudnn-cu13`, `nvidia-cuda-runtime`); the server adds their folders to the DLL
  search path itself. On Linux the libraries must be provided by the system or the container image.
- Language: the model detects the language itself. The configured language and `auto` are not used.
- Precision: the ONNX weights run as exported. The precision setting does not apply to this backend.
- Batching: Parakeet uses the same fair scheduler and the same processing key as the other backends. One scheduler batch
  becomes one `recognize()` call with a list of waveforms, which is a real batched encoder/decoder run.
- Session option `arena_extend_strategy=kSameAsRequested` is set on the CUDA provider. Without it, a single large batch
  leaves onnxruntime's GPU memory arena grown, and later batches of other shapes ran about 20x slower (measured: four
  batches of four clips, 48 s without the option, 2.9 s with it).

Measured on the RTX 5070 Laptop GPU (8 GB), 302 s of audio from the four files in `testaudio/`, after warm-up:

| Scheme | Time | Realtime factor |
| --- | --- | --- |
| one clip per call | 5.3 s | about 57x |
| batches of 4 clips | 2.8 s | about 108x |
| batches of 16 clips | 43.6 s | about 7x |

Batches of 16 long clips are slower than batches of 4 on this card, and the batch-16 runs were the heaviest GPU load in the
measurements. The default `batch_max_audio_seconds` (100 s) keeps scheduler batches in the fast range, so leave it at the
default for this backend. Only the 100 s bound is verified; larger values are untested.

## Optimizations

The local ASR path already utilizes several optimizations:

- configurable GPU model precision via admin settings: `bf16`, `fp16`, `int8_bnb`, `fp8`, or `fp32`
  - `bf16` is the recommended precision.
  - `fp8` is experimental (see "Experimental fp8 Precision" below).
- optional 8-bit Transformers loading through `bitsandbytes` for lower model VRAM usage (`int8_bnb`; Cohere 2.0 then
  decodes without CUDA graphs, and this combination has not been verified)
- `torch.compile(...)` for Whisper models, if available
- Cohere 2.0 CUDA graphs: a recorded decoder-step graph and encoder graphs over bucketed shapes, no `torch.compile`,
  Triton or C++ compiler needed (see "Cohere Transcribe 2.0" above)
- `sdpa` as the attention standard
- `flash_attention_2` only if `flash_attn` is installed
- Batch queue for Whisper
- fair job scheduler (see "Fair ASR Scheduling" below): every request is one job that
  owns its chunk list; batches are composed round-robin across active jobs, so a live
  one-sentence request is never queued behind the chunk backlog of a long recording
- long Cohere recordings (> 60 s) are cut into Silero superchunks before queueing, so the
  scheduler can interleave other requests between them instead of holding the GPU for one
  whole-file call
- real batched inference: Whisper uses one processor/model forward per worker batch;
  Cohere uses sub-batches of at most 16 audio items and performs its own long-audio chunking
- startup warmup of the configured ASR model with a sample clip, or a synthetic clip when
  `testaudio/` is missing (see "Startup Warmup" below)
- idle CUDA-cache trimming, enabled by default (`cuda_memory_trim_after_batch`), 5 s after the
  last local GPU phase of any kind (see "Idle VRAM Trimming" below)
- ReDimNet2 window batching (setting `redimnet_max_batch_size`, 1/2/4/8, default 8) with
  automatic CUDA-OOM batch-size reduction, one shared batch stream across diarization speakers,
  block-vectorized VAD, and lazy audio windows that avoid full recording/speech copies. CUDA
  batches are zero-padded to the next power of two up to the maximum (padding outputs
  discarded); longer window streams run in chunks of the maximum. Every bucket up to the
  maximum is prepared at startup, which prevents the roughly 4-second first-use kernel
  preparation for every new batch dimension. The reserved pool scales with the maximum
  (RTX 5090: 746 / 1442 / 2816 MiB for 2 / 4 / 8). Saving a new value re-warms the loaded
  model and releases the old pool without a restart. This window batch is separate from the
  ASR queue setting `batch_max_segments`; only the four power-of-two buckets are allowed
  (other numbers snap down, 6 -> 4).
- ReDimNet2 and MMS_FA alignment run on the same card as the ASR model (`local_gpu_device`);
  a changed device moves both on save
- serial diarization, ASR, and ReDim phases on the local GPU; an optional cross-process file lease (`GENESIS_GPU_LEASE_PATH`) coordinates Whisper with another GPU process that shares the physical GPU and honours the same lease

### Fair ASR Scheduling

The batch worker follows the same rules as the OmniVoice TTS queue, adapted to the
1000x size spread between a live microphone window and a two-hour recording:

1. **Jobs, not items.** `submit_job(chunks, request_id, processing_key)` registers one
   job per request. The job keeps its chunk views; nothing is fed through a window.
2. **Round-robin batches.** A batch is planned over the active jobs that share the
   anchor's processing key (model, device, language, precision): one chunk per job per
   round until `batch_max_segments` or `batch_max_audio_seconds` is reached. A single
   chunk request therefore lands in the very next batch.
3. **First-chunk fast path** (`scheduler_first_chunk_fast_path`, default on). When a
   request that has not been served yet is present next to jobs that already received
   a batch, the next batch carries only the newcomers' first chunks. Fast-path and
   regular batches alternate, so a long job keeps progressing under a steady stream of
   live requests.
4. **LRU rotation.** Jobs served by a batch move to the end of the active list; the next
   anchor is the job that waited longest, also across processing keys.
5. **Long-job slots.** Jobs with at least `scheduler_long_job_min_chunks` chunks (default
   5) count against `scheduler_max_parallel_long_jobs` (default 2, `0` = unlimited);
   further long jobs wait in FIFO order. Short jobs never wait for a slot.

Batches form on their own: the worker never holds a batch back to wait for more
requests. It plans the batch again once it got the GPU, so requests that arrived while
the GPU was busy share that batch.

`GET /api/admin/queue` exposes `jobs` (active/waiting jobs with progress and queue
wait), `recent_jobs`, and per-batch `unique_request_count` / `fast_path`.

The scheduler only covers ASR batches; a diarization job also runs ReDimNet speaker
clouds, MMS_FA alignment and the 192D verification under the same GPU lock. Those
phases are sliced (`run_sliced_gpu_phase`: 64 ReDimNet windows or 4 alignment chunks
per lock hold, well under a second) and release the lock between slices, so a bulk
diarization job never blocks a live request for longer than one slice either. Measured
before slicing on a 47-minute meeting: alignment held the lock for 23 s and verification
for minutes, and every live request queued behind it.
Cancelling a request (client disconnect, timeout) withdraws every chunk that has not
reached the GPU yet. `batch_max_audio_seconds` (default 100 s) is the lever for both the
wait a live request pays for the running bulk batch (about 1 s per 100 s of audio) and the
VRAM one Cohere batch needs; raise it only on a GPU that is not shared with other services.
- one persistent host worker for every local CUDA phase, so cuDNN/cuBLAS handles and lazy
  kernel state are reused instead of being rebuilt when `asyncio.to_thread` selects a
  different worker

### Growing Recordings (`request.session`)

A meeting that is still running can be sent piece by piece (mode `diarization` only, see
[`diarization` with `session`](docs/API_DOCUMENTATION.md#diarization-with-session-a-recording-that-is-still-running)).
The service keeps the audio and every model result of the recording in memory (`genesis_whisper_server_session.py`),
keyed by the exact samples a model was given. Each piece runs the ordinary pipeline over everything so far and pays
only for what is new. The answer to the last piece comes from the same code and the same inputs as one request over
the whole recording, so a live view needs no second run at the end. Single words can differ, because the speech model
gets its chunks in other batches (0.0 to 0.3 % of the words in recordings of up to 2.3 hours).

- Between two full sorts of the voices only the last five minutes are sorted again (`diarize_tail`). A full sort
  follows after a minute at the earliest, later when sorting takes long; the last piece always sorts everything.
- GPU order: a recording that keeps pace with the clock has a class of its own (`LIVE`) between live requests and
  files. Its slices are a quarter of the usual size: median 33 ms per lock hold, 99 % under 90 ms (RTX 3090). A backlog
  that is sent faster than it was spoken waits with the files.
- Cost, ten minutes with five voices on an RTX 3090, card seconds per minute of audio: one request 2.4, pieces of 60 s
  2.3, pieces of 15 s 3.4. Short pieces cost more because the end of the recording is transcribed again with every one.
- Everything is held in RAM, nothing on disk: about 320 MB per hour of recording, 4 GiB and 32 recordings at most. A
  recording leaves the memory five minutes after its last piece, or after 30 minutes without a new one (five when
  another one needs the room).
- Several recordings share one Python process, so nothing that grows with a recording may hold it: long steps run in a
  thread, and the sorting of hours of speech gives the GIL back (`_average_tree_nb`, `_frame_sums`). Two hours are sorted
  in 12 s, and no other request waits longer than 0.12 s for it (with scipy's tree 58 s and 1.9 s, same machine and load).
  For the same reason `backend/__init__.py` keeps numpy from looking for 2 MB memory pages on Linux.

For changes to the pipeline: every GPU phase asks `session_memory.current()` for what is already known; without a
session it is `None` and nothing changes. A new phase whose result depends on more than its own samples (the end of the
recording, its neighbours, a setting) must put that into its key or stay out of the memory.
`tests/test_meeting_session.py` compares both ways.

### Startup Warmup

The configured ASR model is eager-loaded at startup and warmed with `testaudio/Testaudio_02.wav`
when that file exists, otherwise with a synthetic 4 s clip generated in memory (quiet noise plus a
220 Hz tone at 16 kHz; the transcript is irrelevant). Before this fallback a missing `testaudio/`
made the warmup a silent no-op: no model load, no Cohere graph capture, and the first real request
paid both. After the warmup transcription the ASR CUDA cache is trimmed. ReDimNet is then
eager-loaded and warmed for its CUDA batch buckets up to `redimnet_max_batch_size` (1/2/4/8, largest
first, ~4 s each on an RTX 4090). The prepared shapes stay warm, so the first embedding and later diarization
tail batches avoid first-shape latency spikes; the allocator pool the warmup reserved is released by
the idle trim 5 s later (before, the process idled at 8.5 GB after startup instead of 6.3 GB; measured with the
former default model 03-2026).

Both warmups are best-effort: any warmup failure (for example an unsupported precision) is logged
and never blocks server startup. Batching does not duplicate the model: model weights stay
single-copy, while only temporary activations and the retained CUDA allocator pool scale with the
largest prepared batch. If batch 8 cannot fit, warmup and runtime automatically halve it.

Measured on a shared RTX 4090: the model is about 59 MiB, the reserved allocator/workspace pool after
preparing all buckets 2.8 GiB (previously 5.6 GiB with a single padded batch 16). Embeddings are
unchanged (cosine 1.000000 against the batch-16 server for 1-, 5- and 20-window voice vectors; per
window >= 0.999998 against batch 1). Medians in ms: 1 window 38, 2 windows 37, 5 windows 46, 16
windows 78, 64 windows 343 (bulk throughput ~10 % below batch 16, short live calls no longer pay for 16
padded windows).

ASR warmup, ReDimNet warmup, queued ASR inference, and later embedding inference all execute on the
same persistent host worker. CUDA work was already serialized by the application GPU lock; pinning
it to one worker therefore removes thread-local cold starts without reducing supported throughput.

### Idle VRAM Trimming

The `cuda_memory_trim_after_batch` admin checkbox mirrors OmniVoice's "Auto VRAM trim after batch"
setting and defaults to `true`. Once every local GPU phase has been quiet for 5 s, the batch worker
calls the process-wide `torch.cuda.empty_cache()` (serialized with the local GPU lock, yielding to newly
queued ASR work), so the idle footprint drops to the model floor instead of keeping every pool a bulk job
ever grew. "Every phase" means each `run_blocking_gpu_phase` call: ASR batches, ReDimNet speaker clouds,
MMS_FA alignment, sentence verification, embedding requests, the startup warmups and model reloads. Each
phase restarts the 5 s grace, and a phase that runs while the trim waits for the GPU lock cancels that
trim, so the pool is never released in the middle of a diarization. Measured on the RTX 5090 before
this: the trim only followed ASR batches, so the process idled at about 9.5 GB after a diarization or
an embedding request and 8.5 GB after startup instead of about 6.3 GB (with the former default model 03-2026). The next request re-reserves its pool; measured on an RTX 4090 this costs about +80 ms once for
a padded ReDimNet batch, and steady live traffic (requests every few seconds) never idles long enough
to pay it. Without the trim, a 47-minute diarization job left the process at 17 GB reserved on a 24 GB
card shared with the former DIA service and OmniVoice, Windows paged part of it to system memory, and ReDimNet ran ~100x
slower until the pressure was gone. Disable the option only on a GPU this server has to itself.
Explicit model unload/free-memory operations and emergency CUDA-OOM recovery remain separate from
this automatic setting. The `start.bat` launcher additionally sets
`PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:256` before launch to
reduce reserved-pool fragmentation (note: `expandable_segments` is ignored on Windows).

### Experimental fp8 Precision

The precision setting accepts an experimental `fp8` value that loads the model with
`FineGrainedFP8Config` while keeping `bf16` compute.

- `fp8` is gated on the Hugging Face `kernels` package being importable. If `kernels` is not
  installed, the path falls back to `bf16` (logged), because without `kernels` the model would
  load but inference would fail.
- The `kernels` package is intentionally not installed automatically (it can break model loading);
  install it manually with `pip install -U kernels` if you want real fp8.

Currently not included as a fixed integrated standard:

- explicit Triton-for-Windows setup
- mandatory Flash Attention setup
- the optional Hugging Face `kernels` package required for real `fp8` (intentionally not auto-installed)

Important runtime decision:

- The model loader is no longer dependent on `accelerate` as a mandatory dependency for standard operation.
- Models are moved directly to the target device in the single-GPU/CPU path instead of enforcing `device_map`.

## Admin Login and Client API Keys

The admin area is protected by an httpOnly browser session cookie after username/password login.

Principle:

- the default account on a fresh deploy is `admin` / `admin`
- first login requires a password change
- `/api/admin/auth/login`, `/logout`, `/whoami`, and `/change-password` manage the browser session
- all operational `/api/admin/...` routes require a valid session and block access until the first password change is complete
- `/api/admin/api-keys` lets admins create or delete client API keys
- the public transcription endpoints stay open while no client API keys exist; once at least one key exists, clients must send `Authorization: Bearer <key>` or `X-API-Key: <key>` on `/transcribe/`, `/v1/audio/transcriptions`, `/v1/models` and `/v2/audio/process` (`/v2/capabilities` stays public)
- users, sessions, and client API keys are stored hashed/serialized in [`logs/genesis_whisper_secrets.json`](x:/dev/G3_WHISPER/logs/genesis_whisper_secrets.json)

## HTTPS Access (optional)

Off by default. With `G3_TLS_ENABLED=1` the server also listens on `https://<host>:17861` with the same API, uploads and API keys (TLS 1.2 or newer, HTTP/1.1). The HTTP port `7861` stays as it is.

| Variable | Meaning |
| --- | --- |
| `G3_TLS_ENABLED` | `1` switches the HTTPS port on |
| `G3_TLS_PORT` | HTTPS port (default `17861`, HTTP port + 10000); a port changed in the dashboard goes first |
| `G3_TLS_HOST` | listen address (default as for HTTP, `0.0.0.0`) |
| `G3_TLS_NAMES` | IPs and host names clients use, comma-separated, for a new certificate, e.g. `192.0.2.10,whisper.example`. Default: this machine's host name and primary IP. Set it when the machine has several networks and always in Docker. Anything that is neither an IP nor a host name is an error |
| `G3_TLS_DIR` | directory of the generated files (default `logs/tls`), writable for the service; in Docker on a volume, else the log warns |
| `G3_TLS_CERT_FILE`, `G3_TLS_KEY_FILE`, `G3_TLS_CA_FILE` | own certificate (with chain), its unencrypted key, and the CA clients should trust (PEM). Nothing is generated then. The CA file is required and holds exactly one root CA (at most 16 KiB) that issued the certificate, directly or through the chain; otherwise HTTPS does not start |

Set them in `.env` in the project root (the server reads it at the start) or as environment variables of the server process; a variable that is already set wins over `.env`. A change needs a restart. `docker-compose.yml` hands the same `.env` to Whisper and OmniVoice, see [docs/README.docker.md](x:/dev/G3_WHISPER/docs/README.docker.md).

- The first start creates a CA of its own and a server certificate for 5 years (`server.key`, `server.pem`, `ca.pem`). The CA's key is never written, so nobody can issue further certificates with it. Back up `logs/tls` like a password.
- Later starts use the same files. They are never replaced or renewed on their own, also not when a file is missing or damaged (HTTPS stays off then), because clients remember the CA. For a new certificate (other names, new term) stop the server, delete the directory, start again, and make the clients trust the new one.
- The end date is checked at the start and once a day: from 60 days before the end the log warns once a day. After the end `GET /v1/tls` shows `enabled: false` with `certificate_expired`. The port stays open, so clients report the expired certificate themselves, and a wrong clock on this machine cuts nobody off.
- The admin dashboard shows IP, port and URL of both ports and the fingerprint of the CA to copy under **Dashboard**, card **Addresses** (the same place in every G3 service).
- The HTTPS port can be changed under **Settings**, panel **Ports** (`PUT /api/admin/ports`), without a restart and without loading models: the new port opens, the choice is saved in `logs/tls-port.json` (next to `G3_TLS_DIR`, as `<directory>-port.json`), then the old port closes. Requests that are running there, streams too, are completed. If the new port is in use or the file cannot be written, everything stays as it was. The certificate stays the same; programs need the new port, and Genesis3 may ask about the fingerprint again. "Reset to default" deletes the file. A damaged file is reported in the log and ignored. The HTTP port is only shown. Versions before this one ignore the file and use `G3_TLS_PORT` again.
- To renew certificates without asking clients again, use an own certificate and keep its CA key outside the service.
- Both ports open only after the warmup, like the HTTP port before.
- The admin dashboard shows the state under **Settings**, panel **HTTPS access**, right above **Ports**: port, SHA-256 of the CA (in groups of four; copying gives the plain 64 digits, as Genesis3 expects them), names, creation and end date, and what to do when HTTPS does not run.
- Clients get port, fingerprints and CA from `GET /v1/tls` (see [docs/API_DOCUMENTATION.md](x:/dev/G3_WHISPER/docs/API_DOCUMENTATION.md)). The log line `[G3_TLS] HTTPS on ...` shows the CA's SHA-256 too: compare it once, the answer over plain HTTP could be forged on the way.
- When HTTPS cannot start (port in use, unreadable certificate, mistyped setting), the HTTP port still runs. The log says `[G3_TLS] ERROR: HTTPS is NOT available`, and `GET /v1/tls` shows `enabled: false` with an `error` code. Clients that have used HTTPS before must report that and not fall back to HTTP on their own.
- After `port_unavailable`, `listener_stopped`, `certificate_error` and `internal_error` the server tries HTTPS again about every 30 s, without a restart and without ever creating a certificate or CA on the way: it uses the certificate it has loaded, or the files once they are restored. The log shows the fault and the recovery, not every attempt. `config_error` and `cryptography_missing` need a restart.
- Monitor `GET /v1/tls` over HTTP and alert when `enabled` is not `true`. `/health` and systemd stay green when only HTTPS is down, and clients without a fallback then lose the service.
- `curl` on Windows (Schannel) refuses the connection in spite of the right `--cacert`, because the CA has no revocation list; add `--ssl-no-revoke`.
- Key file rights: on Linux the generated `server.key` is 0600 and set back to it at every start; an own key that every user can read gets a warning and is not changed. On Windows the generated key is readable by the service account, SYSTEM and Administrators only, but the rights are set once, at its creation, and not checked later; for an own key check them yourself.
- Behind a gateway (G3 Bridge, Caddy, nginx) nothing changes: it keeps using the HTTP port. Do not pass `/v1/tls` on, its port belongs to this machine and not to the gateway.
- Admin dashboard: use one of the two addresses per browser. After a login over HTTPS browsers refuse the session cookie of the HTTP address on the same host until you log out there.

## Environment Variables

The most important environment variables:

- `HUGGINGFACE_TOKEN`
  - needed only for gated Hugging Face repositories (the pyannote segmentation checkpoint, see "Diarization and Profile Matching"); no ASR model of this server is gated
  - **Note:** Can now optionally be configured directly via the Admin Settings UI, which takes precedence over `.env`.
  - **Important:** A token entered only during a manual cache download is not sufficient for later runtime loading. The token must be persisted in Admin Settings or `.env`.
- `GENESIS_GPU_LEASE_PATH`
  - optional path to a file lock shared with another GPU process on the same card that honours the same lease
  - when unset, each process keeps only its existing in-process GPU serialization
- `G3_TLS_ENABLED`, `G3_TLS_NAMES` and the other `G3_TLS_*` variables
  - the optional HTTPS port, see [HTTPS Access](#https-access-optional)
- `DIA_SERVER_BASE_URL`, `DIA_SERVER_API_KEY`, `DIA_REQUEST_TIMEOUT_SECONDS` are no longer read (the external
  G3_DIA service was removed); an old `.env` that still sets them is ignored

## Persistent Data and Logs

The server stores runtime data under [`logs`](x:/dev/G3_WHISPER/logs).

Important files:

- `logs/genesis_whisper_settings.json`
  - persisted server settings; on a fresh install (no file yet) the server creates it with the defaults plus the
    `24GB VRAM` preset (see "Default Settings")
- `logs/genesis_whisper_settings.seed.json`
  - optional machine-specific first-start values (the Docker entrypoint writes the `/app/models` cache path here);
    read only while no settings file exists
- `logs/genesis_whisper_secrets.json`
  - admin users, browser sessions, and client API key metadata
- `logs/debug.json`, `logs/debug.log`
  - state of the debug switch, and what it records; both exist only while debug recording is on (see "Privacy and Debug
    Recording")
- `logs/tls/`
  - CA, certificate and private key of the optional HTTPS port, created when it is first switched on; never replaced on its own
- `logs/tls-port.json`
  - the HTTPS port chosen in the dashboard; missing while the default applies
- `logs/debug-audio/`
  - temporary, byte-identical original uploads, retained only while debug recording and `debug_retain_history_audio` are
    both on
  - purged when one of them is switched off or runs out and on every server start and shutdown

### Privacy and Debug Recording

Transcripts are written to disk only while debug recording is on. It is off by default.

Debug off:

- No transcript, sender IP, file name or access line is written to disk or to the console. Start, model loading and
  errors are still logged; an error of a request, or one that nobody catches, shows its type and code location, not its
  text, because the text can quote the input.
- The admin history, the recent batches and the recent jobs live in memory for 5 minutes after their end. The history
  shows the number of characters instead of the text. Counters and averages (since the server start) stay.
- The progress of a finished request (`GET /v2/progress/{progress_id}`) goes after 285 s.

Debug on or off:

- `ffmpeg` needs an upload as a file, so a copy (`genesis-whisper-input-*`) lies in the temporary folder of the system
  while it is converted. If the server is killed meanwhile, the copy goes within 5 minutes after the restart.
- Each client API key keeps its sums and the day of its last use, not the time.

Debug on (Settings tab, "Debug recording", or `PUT /api/admin/debug`), for 1 hour (default), 8 hours, 24 hours or until
it is switched off:

- `logs/debug.log` (readable by the service account only) records transcripts, sender, request paths, durations, detected
  languages and full error texts; the history keeps the texts. A banner on every tab shows that it is on.
- The choice survives a restart. A missing, unreadable or expired `logs/debug.json` means off.
- Switching it off, or the end of the time, deletes `debug.log`, the texts in the history and the retained audio.

Before going back to a version without this switch, switch debug off while the server still runs. An older version ignores
`logs/debug.json`, `logs/debug.log` and `logs/debug.log.1`: the recordings would stay, and "until I switch it off" would
be on again after the next update. If the server no longer starts, delete these three files by hand.

The first start of this version with debug off deletes `logs/transcription_log.jsonl`, the transcript log of older
versions, for good. Copy it before the update if you still need it. Files where the operating system collects the output
of the service (for example `service.log` of a systemd unit) are not touched; empty them once by hand.

## Default Settings

The active default values come from [backend/genesis_whisper_server_storage.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_storage.py).

A fresh install (no `logs/genesis_whisper_settings.json` yet) starts with these defaults plus the built-in
`24GB VRAM` tier (`FIRST_START_PRESET` in `backend/genesis_whisper_server_presets.py`): `batch_max_audio_seconds`
`400`, `redimnet_max_batch_size` `4`, bf16, CUDA graphs and trim on (see "GPU Tier Presets"). The server saves the
result and logs one line naming the preset, so the dashboard shows what runs. It is a single-card tier and leaves
`local_gpu_device` at `auto`; the two-card `24+8 VRAM` tier is never applied automatically. Existing installs (a
settings file exists) keep their saved settings. In Docker the entrypoint only seeds the model cache path into
`logs/genesis_whisper_settings.seed.json`, so a fresh container gets the tier as well, with `/app/models` kept.

Plain defaults:

- `local_model`: `CohereLabs/cohere-transcribe-2.0`
- `local_gpu_device`: `auto`
- `local_model_precision`: `bf16` (the default of Cohere 2.0; a Whisper model without a saved precision runs `fp16`)
- `local_model_cache_path`: `.\models`
- `transcription_language`: `auto`
- `batch_max_segments`: `16`
- `batch_max_audio_seconds`: `100.0`
- `cuda_memory_trim_after_batch`: `true`
- `cohere_cuda_graphs`: `true` (Cohere 2.0; applies on the next model load)
- `cohere_language_detection`: `true` (Cohere 2.0 + `auto` labels the language per request; off, 2.0 decodes with its own detection and
  results report `auto`)
- `redimnet_max_batch_size`: `8` (1/2/4/8; applies on save, no restart)
- `debug_retain_history_audio`: `false`
- `huggingface_token`: empty string
- `segmentation_model_path`: empty string = find the segmentation-3.0 checkpoint in the model cache
- `speaker_turns_enabled`: `true` (offered only while the segmentation checkpoint is usable)

Settings files from before the DIA removal may still contain `diarization_engine`,
`dia_server_base_url` or `dia_api_key`: they load without error, the keys are ignored and
the next save drops them. The diarization always runs in this process.

Settings files from before the removal of Cohere Transcribe 03-2026: a saved `local_model` (also a saved preset, or a
`model_profiles` entry unless 2.0 already has its own) that names `CohereLabs/cohere-transcribe-03-2026` is migrated to
`CohereLabs/cohere-transcribe-2.0` on load, with one log line; the saved `local_model_precision` is kept. If 03-2026
was the active model and the file already holds an own `model_profiles` entry for 2.0, 2.0 runs with that profile's
values instead (as after a model selection). `language_detection_model` (the removed Whisper detector) is ignored on
load and dropped by the next save, and so is `batch_wait_time_ms` (the removed batch wait), also in a saved preset or
`model_profiles` entry. Model files on disk are never deleted by the server.

One behaviour changes with the migration: with `transcription_language` `auto` and `cohere_language_detection` off,
03-2026 decoded German (`de`); 2.0 decodes with its own language identification. An install that relied on that
combination for German must set `transcription_language` to `de`.

## Admin Endpoints

Active admin routes:

- `POST /api/admin/auth/login`
- `POST /api/admin/auth/logout`
- `GET /api/admin/auth/whoami`
- `POST /api/admin/auth/change-password`
- all of the following require a completed admin login session
- `GET /api/admin/api-keys`
- `POST /api/admin/api-keys`
- `DELETE /api/admin/api-keys/{key_id}`
- `GET /api/admin/settings`
- `PUT /api/admin/settings`
- `GET /api/admin/settings/presets`
- `PUT /api/admin/settings/presets/{name}`
- `DELETE /api/admin/settings/presets/{name}`
- `GET /api/admin/models`
- `POST /api/admin/models/select`
- `PUT /api/admin/models/served`
- `POST /api/admin/models/download`
- `POST /api/admin/models/delete`
- `GET /api/admin/stats`
- `GET /api/admin/history/{history_id}/audio`
- `POST /api/admin/history/{history_id}/retry`
- `GET /api/admin/queue`
- `GET /api/admin/debug`
- `PUT /api/admin/debug`
- `GET /api/admin/ports`
- `PUT /api/admin/ports`
- `POST /api/admin/benchmark`

Admin settings updates are partial merges: omitted fields retain their saved values, so
older clients do not erase newer settings. Unknown fields (for example the removed
`diarization_engine`, `dia_server_base_url`, `dia_api_key`, `language_detection_model`,
`batch_wait_time_ms` of an older admin UI or client) are accepted and ignored. A
`local_model` that names the removed `CohereLabs/cohere-transcribe-03-2026` is treated
as `CohereLabs/cohere-transcribe-2.0`.

### Served Models

Only the server decides which ASR models are in memory; no client request ever loads a model the admin did not
configure. The setting `loaded_models` is the ordered list of served models, `local_model` is the default among them:

```json
"local_model": "CohereLabs/cohere-transcribe-2.0",
"loaded_models": [
  { "id": "CohereLabs/cohere-transcribe-2.0" },
  { "id": "openai/whisper-large-v3-turbo", "local_gpu_device": "cuda:1", "local_model_precision": "fp16" }
]
```

- Entries are catalog ids, at least one, no repeats, order kept. A default that is not served becomes the first entry.
- **Per-model overrides** (`LOADED_MODEL_OVERRIDE_KEYS` in `backend/genesis_whisper_server_storage.py`):
  `local_gpu_device` (so a second model can live on the second card, e.g. `cuda:1` = RTX 2070 SUPER), `local_model_precision`,
  `batch_max_segments`, `cohere_cuda_graphs`, `transcription_language` (used when a request names none). A missing override
  means the value the model runs with today: the top-level settings for the default model, its `model_profiles` entry
  (or its start tier) for any other model. Everything else (scheduler, ReDimNet, CUDA trim, auth, diarization, language
  detection switch, cache path) stays service-wide. Unknown keys are dropped.
- **Migration:** a settings file without `loaded_models` serves `[{ "id": <local_model> }]` with no overrides, i.e. exactly
  what it served before. Presets never set `loaded_models` (a preset applied through Save Settings only changes the
  default model's top-level values).
- **Startup:** every entry is loaded and warmed up one after the other, the default first, each with its own values and
  its own CUDA graphs. A model that is not downloaded or fails to load is logged and shown as `failed`; the others still load.
- **Admin apply:** `PUT /api/admin/models/served` (admin UI: Models tab, one "Models" table: Loaded, Default, Overrides, Download and Delete per model) loads added models, unloads removed
  ones (queued jobs of a removed model move to the default model) and reloads only entries whose load values (device,
  precision, cache path, own CUDA-graph switch) changed. An unload releases only that model's memory and CUDA graphs;
  `torch.compile`'s global cache (the compiled Whisper graphs and their CUDA-graph pool) is reset when the unloaded model
  was compiled and no other compiled model stays, and when no model stays at all. `PUT /api/admin/settings`, model
  selection and `PUT /api/admin/models/served` never apply at the same time (a second one is `409`).
- **Settings form = the default model:** a value the form changes replaces the default entry's own override of that key
  (otherwise the override would keep winning); values sent unchanged leave the override alone.
- **Batch size per model:** `batch_max_segments` of an entry is the most items in one forward pass of that model (Whisper
  and Cohere split a larger planned batch), so a model on an 8 GB card never gets more at once. The batch planner itself
  still groups by the global value.
- **bf16 per card:** bf16 needs compute capability 8.0 (Ampere or newer) on the card the model goes to. On an older card
  (RTX 2070 SUPER) a `bf16` setting loads in `fp16` with a warning in the log (`fp8` fails there); the admin editor marks
  such a device (`options.devices[].bf16: false`) and does not offer `bf16` for it.
- **Requests:** `/v1/audio/transcriptions` `model` and `/v2/audio/process` `request.model` pick a served model; without one
  the default model runs, whatever language the request names (there is no routing by language). A language the chosen
  model cannot transcribe is `422` as before. The per-model lists (`/v2/capabilities` `models[].languages`, which clients
  use to pick a model by language) are real: Cohere Transcribe 2.0 its 14 languages (no `uk`), Whisper every option
  incl. `uk`, Parakeet TDT v3 `de en fr it es pt el nl pl uk` (no `ar vi zh ja ko`).
  A model that is not served: v1 `404` `model_not_loaded`, v2 `422` `MODEL_NOT_LOADED`, both with `loaded_models`.
  A served model that is not resident (failed load, still loading) may be (re)loaded by the batch worker from the local
  cache, never downloaded (only an admin action or the server's own start downloads). A failed request-path load is
  not retried with the same values for 60 s (`LOAD_RETRY_BACKOFF_SECONDS`), so requests do not hold the GPU lock for a
  load that keeps failing; admin loads always try. The lowest load function refuses every id that is not in
  `loaded_models` unless an admin action asks for it.
- Queued jobs of a removed model move to the default model; one whose request language the default cannot do (`uk` on
  Cohere) fails like a direct request instead of running in the wrong language.
- The admin benchmark and the Playground offer only served models.
- One GPU lock serialises all models; two models give choice, not parallelism. VRAM of a second model has to be measured
  on the target card before enabling it.

### Model Selection

A model selection is the setting `local_model`, the default of the served models. The
order in the admin is: pick the model, then its presets, then its settings. Selecting a model that is not served yet
puts it in the place of the old default in `loaded_models` (the old single-model switch); selecting a served model
only makes it the default.

- `MODEL_SETTINGS_FIELDS` (`backend/genesis_whisper_server_storage.py`) lists the fields each
  backend really reads, `SERVICE_SETTINGS_FIELDS` the service-wide ones. `GET` and
  `PUT /api/admin/settings` return them as `model_fields` and `service_fields`.
- `POST /api/admin/models/select` is the switch. It answers `409` for a model that is not
  downloaded, keeps the tuned values of each model in `model_profiles`, and on a failed load
  restores the previous selection and model and returns the real error with HTTP 500. Requests
  accepted during that failed selection run on the restored model. Selecting the active model
  while it is not loaded retries the load.
- A model selected for the first time starts from the tier it owns (Cohere 2.0 `24GB VRAM`,
  Parakeet `Parakeet 8GB VRAM`), a Whisper size keeps the current values, except that it does not
  take over Cohere 2.0's precision: selected from 2.0 it starts with `fp16` (bf16 is measured for
  2.0 only). In both cases it takes the old model's language, so clients keep getting the same
  language: `/transcribe/` and `/v1/audio/transcriptions` cannot send one. `auto` stays `auto`,
  with Cohere's language detection on or off (every model with `auto` identifies the language itself).
- `model_profiles` is one extra key in the settings file. All other keys stay top-level, so
  provisioning scripts keep editing them directly, and `PUT` with `local_model` keeps working.
- The admin form sends `expected_local_model` with `PUT`. When another model became active
  since the form was loaded, nothing is saved and the answer is `409`, so the old model's values
  never land on the new one. Callers that omit the field are not checked.
- `POST /api/admin/models/delete` refuses the active model with `409`, and any model while a
  selection runs.
- Language validation follows the model a request runs on: Cohere Transcribe 2.0 takes its 14 languages, Whisper every
  option (incl. `uk`), Parakeet its European ones (`de en fr it es pt el nl pl uk`); Parakeet ignores the language.

Settings presets: the admin settings panel offers the built-in GPU tiers `32GB VRAM`
(RTX 5090) and `24GB VRAM` (RTX 4090 or RTX 3090), both with every G3 service on one card, and
`24+8 VRAM` (Whisper on the 24 GB card of a 3090 + 2070S box; the GPU is picked by card
size; the diarization runs inside Whisper, so the 2070S is not used by this service), plus presets saved from the current form. Loading a preset only fills the form;
Save Settings applies it. Presets hold only model, device, precision, batching, scheduler
and VRAM settings, never the token, the language or the model cache
path; saved presets live in `logs/genesis_whisper_presets.json`. With Cohere 2.0 only the
`32GB VRAM` tier is measured so far (see "GPU Tier Presets" below). A preset belongs to a model: the
listing derives `model_id` (the three GPU tiers Cohere 2.0, `Parakeet 8GB VRAM` Parakeet, saved
presets their `local_model`, `null` fits every model) and `?model_id=` filters by it.

### GPU Tier Presets

The three GPU tiers belong to Cohere Transcribe 2.0. Measured with it on the RTX 5090 (2026-12-15, server, bf16 +
ReDimNet2-B6 + MMS_FA, native language detection). The numbers are whole-card VRAM; the card carried about 0.9 GB of
desktop. The table was taken with the first CUDA-graph implementation (about 1.2 GB of graphs); with the current step
graphs (about 0.74 GB) the same card idled at 7.5 GB and peaked at 10.2-12.0 GB over the three test files.

| Tier | Values | Idle | Peak |
| --- | --- | --- | --- |
| `32GB VRAM` | bf16, `cohere_cuda_graphs` on, `batch_max_segments` 16, `batch_max_audio_seconds` 400, trim on, `redimnet_max_batch_size` 8 | 7.4 GB (whole card, after startup) | 12.9 GB (whole card, during a diarization) |
| `24GB VRAM` | same, `redimnet_max_batch_size` 4 | not measured with Cohere 2.0 yet | not measured with Cohere 2.0 yet |
| `24+8 VRAM` | same as `24GB VRAM`; `local_gpu_device` = the 24 GB card | not measured with Cohere 2.0 yet | not measured with Cohere 2.0 yet |
| `Parakeet 8GB VRAM` | `local_model` Parakeet TDT 0.6B v3 (ONNX), `batch_max_segments` 4, `batch_max_audio_seconds` 100, `redimnet_max_batch_size` 2, trim on; no device pinning | ~3.3 GB (Parakeet alone) | ~5.2 GB (Parakeet alone; ReDimNet and MMS_FA on the same card not measured) |

Not measured with Cohere 2.0 yet: every card below the RTX 5090. That covers the 24 GB cards (RTX 4090, RTX 3090),
the 3090 + 2070S box with its other services on the 3090, and 8 GB cards. The two 24 GB tiers keep the values they
had; whether their peak still leaves the headroom those boxes need has to be measured on that hardware before it is
relied on.

Why these values (apart from the precision they were chosen with the former default model 03-2026 on the RTX 5090,
2026-10-16, and were kept unchanged for 2.0; the throughput and timing numbers below are from that run):

- `batch_max_audio_seconds` on a 60-min transcription: 50 s 207x, 100 s (default) 283x,
  200 s 336x, 400 s 393x, 800 s 398x real time. At 400 s the batches hit the 16-segment cap.
  The cost is latency: a live request can wait about 0.9 s behind one bulk batch instead of
  about 0.37 s.
- ReDimNet batch 8 / 4 / 2 reserves 2816 / 1442 / 746 MiB (384 / 213 / 110 windows/s), whatever
  the ASR model. A 60-min diarization took 19.6 s at 8 and 23.2 s at 4.
- bf16 is the precision 2.0 was measured with (faster than fp16, same text).
- There is no batch wait to tune: batches form on their own while the GPU is busy (see
  [Fair ASR Scheduling](#fair-asr-scheduling)).
- There is no `8+24 VRAM` tier: Cohere 2.0 next to ReDimNet and MMS_FA on an 8 GB card is not measured.

`debug_retain_history_audio` is a diagnostics-only, default-off setting for investigating
sporadic latency and transcription differences. It works only while debug recording is on (see
"Privacy and Debug Recording"). Then successful requests through
`/transcribe/`, `/v1/audio/transcriptions`, and every v2 mode retain the original upload for
as long as their row remains among the 25 entries shown in the admin history. Failed requests
and admin benchmarks are not retained. Each source file is limited to 256 MiB and the shared
debug store to 2 GiB; capture failures never fail an otherwise successful transcription.

Available history audio can be downloaded byte-for-byte or retried directly from its table
row. Retries use the current server/model settings and preserve the original transcript mode:
legacy voice identification maps to `transcript_embedding`, while legacy/v1 transcription and
v2 `transcript` map to `transcript`. v2 `transcript_embedding` remains unchanged. Pure
`embedding` and `diarization` entries can be downloaded for manual testing but cannot be
retried directly because speaker profiles and diarization request metadata are intentionally not
retained. Disabling the setting or debug recording immediately blocks new access and safely removes all retained
audio after active downloads or retries finish.

## API Endpoints

Active open routes:

- `POST /transcribe/`
- `POST /v2/audio/process`
- `GET /v2/capabilities`
- `GET /v1/models`
- `GET /v1/load`
- `GET /v1/tls` (never needs a key)
- `GET /health` (never needs a key): JSON with the served models and their state, always `200` while the server answers
- `POST /v1/audio/transcriptions`
- `GET /docs`
- `GET /openapi.json`

Frontend delivery:

- `GET /`
- `GET /admin`
- `GET /admin/{full_path:path}`
- `GET /{full_path:path}`

SPA Behavior:

- `GET /` serves a public landing page that explains the open transcription API and the protected admin dashboard
- `/admin` and `/admin/...` serve the admin SPA
- static frontend assets are served directly
- unknown non-API paths fall back to the public landing page
- paths under `/api/` are not accidentally passed through to the frontend

## Startup and Operation

### One-Click Start

The standard launcher entry points are:

```bat
start.bat
```

```bash
bash ./install.sh
bash ./start.sh
```

Platform split:

- `start.bat` is the Windows-first launcher and performs setup plus start in one step.
- `install.sh` is the dedicated Linux/Unix setup step.
- `start.sh` is the Linux/Unix launcher and calls `install.sh` automatically unless `SKIP_INSTALL=1` is set.
- both launchers start the server via `python -m backend.genesis_whisper_server`

What the launcher/install flow handles:

- creating a local `venv` under [`venv`](x:/dev/G3_WHISPER/venv) if not already present
- updating `pip`, `setuptools`, `wheel`
- installing PyTorch
- installing Python dependencies from [requirements.txt](x:/dev/G3_WHISPER/requirements.txt) or updating them if the file changed
- generating `frontend/node_modules` via `npm install` if missing or if `frontend/package*.json` changed since the last dependency install
- building the frontend via `npm run build` if the build is missing or stale
- warning if `ffmpeg` is not available on `PATH`
- starting the server afterwards

Note:

- The project intentionally uses `venv` and not `.venv`.
- `start.bat` is the Windows-first default launcher.
- On Linux/Unix, `bash ./install.sh` is the safest invocation because executable bits are not always preserved in ZIP/Git-on-Windows workflows.
- `install.sh` auto-selects PyTorch from PyPI on CPU-only Linux and switches to CUDA 12.8 wheels if `nvidia-smi` is available.
- `TORCH_INDEX_URL` can be set to force a specific PyTorch wheel index on Linux/Unix.
- `start.sh` performs setup first by default and then starts the server.

### Manual Frontend Commands

```powershell
cd frontend
npm install
npm run build
```

### Manual Python Dependencies

```powershell
.\venv\Scripts\pip.exe install -r requirements.txt
```

Linux / Unix equivalent:

```bash
./venv/bin/pip install -r requirements.txt
```

The torch stack is deliberately not part of `requirements.txt` — it needs the CUDA wheel index, and
`install.sh` installs it *before* `requirements.txt` (`install_torch_stack`). On a manual install,
install it first and from the same index:

```bash
./venv/bin/pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

`torchaudio` is a hard runtime dependency, not an optional extra: the ReDimNet2 speaker recognizer
and the word-level timestamps (`torchaudio.pipelines.MMS_FA`) load through it. Without it the server
still transcribes and still reports healthy, but every diarization request answers
`503 MODEL_UNAVAILABLE`. A PyPI `torchaudio` next to a CUDA `torch` is worse than missing — it fails
at import with `Could not load this library: _torchaudio.so`. `install.sh` checks
`import torch, torchaudio` after the Python dependencies and repairs both cases.

## Important Repository Areas

Actively relevant:

- [`frontend`](x:/dev/G3_WHISPER/frontend)
- [`logs`](x:/dev/G3_WHISPER/logs)
- [`models`](x:/dev/G3_WHISPER/models)
- [`testaudio`](x:/dev/G3_WHISPER/testaudio)
- the active [`backend`](x:/dev/G3_WHISPER/backend) package
- [start.bat](x:/dev/G3_WHISPER/start.bat)
- [install.sh](x:/dev/G3_WHISPER/install.sh)
- [start.sh](x:/dev/G3_WHISPER/start.sh)
- [requirements.txt](x:/dev/G3_WHISPER/requirements.txt)

Do not consider as active runtime source:

- [`marked_for_delete`](x:/dev/G3_WHISPER/marked_for_delete)

This directory deliberately contains legacy files, backup/alternate paths, and discarded helper scripts.

## Available Helper Scripts

### Legacy Password Hash Helper

[backend/genesis_whisper_password_hash.py](x:/dev/G3_WHISPER/backend/genesis_whisper_password_hash.py)

Purpose:

- generic PBKDF2-SHA256 hash generator
- not part of the active browser login flow

### Load Test

[backend/genesis_whisper_batch_load_test.py](x:/dev/G3_WHISPER/backend/genesis_whisper_batch_load_test.py)

Purpose:

- sends many parallel requests to the running server
- can validate admin access and include Queue snapshots by passing `--admin-password`
- helps measure throughput, batch behavior, and stability

## File Formats

The server accepts audio files and, via decoding, video files as sources. The exact robustness depends on the installed local audio/codec dependencies.

Notes:

- Formats directly readable by `soundfile` work without external tools.
- For many video/container formats and some audio codecs, `ffmpeg` on `PATH` is required for the fallback decode path.
- The `ffmpeg` fallback stages its input as a seekable temporary file. This also supports MP4/M4A/MOV files whose `moov` metadata is stored after the media payload instead of at the beginning.
- Public uploads and admin benchmark uploads are decoded from the spooled upload stream in a worker thread, avoiding an additional full-file RAM copy and blocking work on the async request loop.
- In v2 `diarization` mode the decoded audio is diarized in this process; the upload is not sent anywhere else.

The admin benchmark also accepts audio or video and uses the same audio loading path.

## Shared Admin UI Files

These files are byte-identical in G3_EMBED, G3_RERANK, G3_WHISPER and G3_OmniVoice (G3 admin UI standard, schema 2).
Never edit them in one repo only: change all four copies identically and check that `sha256sum */frontend/src/<file>`
prints one hash per file.

- `frontend/src/g3-base.css`, `frontend/src/perf.css`: tokens, base look, performance graph styles
- `frontend/src/PerfPanel.tsx`, `frontend/src/ApiKeysPanel.tsx`, `frontend/src/Toasts.tsx`, `frontend/src/usePolling.ts`
- `frontend/src/ServedModelsPanel.tsx` + `frontend/src/served-models.css`: the Models page core (download, delete,
  Loaded/Default, per-model overrides, apply bar) and the header helpers `servedStateBadge` / `servedModelsChip`;
  each repo maps its API into the component's types with a small adapter in repo code
- `frontend/src/TlsPanel.tsx`: panel "HTTPS access" on the Settings tab
- `frontend/src/PortsPanel.tsx`: card "Addresses" on the Dashboard tab and panel "Ports" on the Settings tab
- backend `g3_debug.py`, `g3_gpu.py`, `g3_load.py`, `g3_tls.py` with `tests/test_g3_debug.py` and `tests/test_g3_tls.py`

## Known Quirks and Specifics

- `python-multipart` is required for FastAPI form uploads and is part of [requirements.txt](x:/dev/G3_WHISPER/requirements.txt).
- `librosa` is required by parts of the local ASR stack and is therefore explicitly part of [requirements.txt](x:/dev/G3_WHISPER/requirements.txt).
- `httpx` is needed by the FastAPI/Starlette `TestClient` of the test suite and `filelock` provides optional cross-process GPU coordination.
- The server has been migrated to FastAPI Lifespan. Old event handler calls should not be reintroduced.
- If a model cannot be loaded, the API and benchmark will bubble up the specific loader error instead of just a generic message.
- For models wrapped with `torch.compile(...)`, do not use truthiness checks like `if not model`. Always explicitly check `is None` instead.
- The admin frontend intentionally uses the German number format for metrics so that RTF, seconds, and VRAM values remain unambiguously readable.
- The active speech detection path is energy-based. The `webrtcvad` helper implementation is currently not used in the main runtime flow.
- The OpenAI-compatible `POST /v1/audio/transcriptions` route currently uses the active saved server model/settings and mainly varies the response shape for client compatibility.
- Cohere 2.0 is only treated as cache-ready when its local snapshot contains `config.json`, `processor_config.json`, `tokenizer_config.json`, `tokenizer.json` and the weights (`model.safetensors` or its index). Incomplete snapshots are intentionally surfaced as `partial`.
- Snapshots of the removed `CohereLabs/cohere-transcribe-03-2026` (`models--CohereLabs--cohere-transcribe-03-2026`) and the `hf_modules` folder of its remote code stay on disk; the server no longer lists, loads or deletes them. Removing them is an operator decision.
- `bf16` is the most robust precision choice; experimental `fp8` needs the optional `kernels` package.
- On Windows, Hugging Face may warn about degraded cache behavior without symlink support. Developer Mode or elevated execution improves this, but the cache still works without it.
- Existing 512-D voice profiles are incompatible with the new 192-D model space and are not converted automatically. Recreate each profile from its reference audio before using it with v2.
- Existing 512-D model/cache files are left on disk deliberately; removing them is an operator decision and not part of startup migration.
- `__pycache__` might reappear locally. This is normal and not source code.

## Git & AI Agents: Saving Code (Push)

This repository is connected to GitHub. Since AI assistants often run in the background, they generally cannot interact with interactive login prompts from the *Windows Git Credential Manager*. The authentication process would stall.
Therefore, if an AI agent is tasked with managing code and pushing, the following workflow applies:

1. AI agent checks the status and keeps the `.gitignore` clean.
2. AI agent commits local changes via `git add -A` and `git commit -m "..."`.
3. The AI agent then instructs the user to manually execute the command `git push` (or `git push -u origin main`) in their **own visible terminal**.
4. The user executes the push and logs in - if prompted by Git - via the pop-up UI window.

## Working Rules for Future Changes

- Do not reactivate old OpenAI/Voxtral/Gradio paths unless explicitly requested.
- Reconcile `README.md` against real code after every relevant change.
- Update `docs/CHANGELOG.md` after every relevant change.
- New runtime paths, files, or endpoints must be documented in this README.
- If something is only tentatively being removed, move it to [`marked_for_delete`](x:/dev/G3_WHISPER/marked_for_delete) first instead of deleting it immediately.

## Quick Overview for New Sessions

If someone needs to understand the repo quickly, the most important entry points are:

1. [README.md](x:/dev/G3_WHISPER/README.md)
2. [API_DOCUMENTATION.md](x:/dev/G3_WHISPER/docs/API_DOCUMENTATION.md)
3. [backend/genesis_whisper_server.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server.py)
4. [backend/genesis_whisper_server_api.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_api.py)
5. [backend/genesis_whisper_server_admin.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_admin.py)
6. [backend/genesis_whisper_server_local_asr_engine.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_local_asr_engine.py)
7. [backend/genesis_whisper_server_batching.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_batching.py)
