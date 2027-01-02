# API Documentation

This document describes the API surface that is currently implemented in the repository. If this file and the code diverge, the code wins until the documentation is updated in the same work step.

Primary server entry point:

- [backend/genesis_whisper_server.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server.py)

Relevant route implementations:

- [backend/genesis_whisper_server_api.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_api.py)
- [backend/genesis_whisper_server_v2.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_v2.py)
- [backend/genesis_whisper_server_admin.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_admin.py)
- [backend/genesis_whisper_server_auth.py](x:/dev/G3_WHISPER/backend/genesis_whisper_server_auth.py)

## Base URL

Default local server URL:

- `http://127.0.0.1:7861`
- `https://<host>:17861` when the optional HTTPS port is on (same routes and API keys, see [`GET /v1/tls`](#get-v1tls))

OpenAPI / interactive docs:

- `GET /docs`
- `GET /openapi.json`

## Authentication

Open/public routes:

- no API key is required while no client API keys exist
- once at least one client API key exists, clients of `/transcribe/`, `/v1/audio/transcriptions`, `/v1/models` and `/v2/audio/process` must send `Authorization: Bearer <key>` or `X-API-Key: <key>`; `/v2/capabilities`, `/v1/tls` and `/health` stay public
- the logged-in admin session is accepted instead of a key (the admin Playground); an explicitly sent wrong key is still a 401

Protected admin routes:

- use a username/password login and an httpOnly same-origin session cookie
- the default fresh-deploy account is `admin` / `admin`
- the first login forces a password change before operational admin routes are available
- users, sessions, and client API keys are stored in [`logs/genesis_whisper_secrets.json`](x:/dev/G3_WHISPER/logs/genesis_whisper_secrets.json)

Client API key example:

```http
Authorization: Bearer whisper_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
X-API-Key: whisper_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

## Versioned Audio Processing API

### `POST /v2/audio/process`

This is the versioned API for transcription and voice processing. It accepts
`multipart/form-data` with these parts:

- `file` (required): an audio or video upload
- `request` (required): UTF-8 JSON with `schema_version: "2.0"` and a `mode`; the JSON part is limited to 16 MiB

The four modes are:

- `embedding`: returns exactly one 192-D recording-level ReDimNet2 embedding; it does not run ASR or diarization
- `transcript`: returns a cleaned transcript; it does not run diarization
- `transcript_embedding`: returns a cleaned transcript and normally one 192-D recording-level embedding; it does not run diarization. If no suitable embedding window exists, the transcript is still returned as a partial success with `embedding: null` and a warning
- `diarization`: runs the in-process speaker separation (seg-3.0 + ReDimNet2, "V5-fast") and, by default, the WXC transcribe-first pipeline
  (Silero speech regions -> ~25s superchunks -> ASR -> MMS_FA word timestamps ->
  gated diarization speaker skeleton -> sentence-level 192D speaker verification), matches
  optional known ReDimNet2 profiles, and returns unknown/unresolved speaker vectors.
  The header `X-G3-Pipeline: turns` restores the legacy per-turn ASR path for one
  request. Diarization responses additionally carry `result.chunking`,
  `result.speaker_verification` (applied relabelings with `verified_from` on the
  segment, plus flags), the timing keys `vad` / `alignment` / `verification`, and a
  guaranteed unknown-speaker listening sample with `audio.quality_tier`
  (`clean` | `relaxed` | `turns_fallback`).

Known-speaker matching: a `ready` cluster matches a profile under cosine `0.60` /
support `0.60`. A cluster flagged `low_support` or `mixed_cluster` is only assigned
to an explicitly enrolled profile under a stricter bar (cosine `>= 0.75` **and**
support `>= 0.80`); weaker evidence stays `unresolved`. Such an assignment keeps the
cluster's `embedding_status` and adds a `KNOWN_SPEAKER_IMPERFECT_CLUSTER` warning
(with `speaker_id`, `diarization_speaker_id`, `status`) so the audio-quality caveat
remains visible.

The request JSON accepts an optional top-level `model`: the id (any case, or the short name after the `/`) of one of
the models this server serves (`GET /v2/capabilities` `models[].id`). Without it the server's default model runs,
whatever `language` the request names; there is no routing by language. A model that is not served is
`422 MODEL_NOT_LOADED` with `error.details.loaded_models` (the served ids, default first) and is never loaded by the
request. Genesis3 and older clients send no `model` and keep getting the default model.

The request JSON accepts an optional top-level `language`. Accepted values are
`auto` plus the ISO 639-1 codes

`ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`

which are exactly the 14 languages Cohere Transcribe 2.0 has a language token
for, plus `uk` for Whisper and Parakeet models (Parakeet: only `de en fr it es pt el nl pl uk`). The language must be one the model
the request runs on can do (`models[].languages` of `GET /v2/capabilities`):
`uk` on Cohere Transcribe 2.0 is `422 INVALID_REQUEST`, as before. On Whisper
backends `auto` enables Whisper's own detection; Parakeet ignores the language.
Note that Cohere treats the language as a decoder prompt prior, not a hard
constraint: clearly spoken passages in another supported language may still be
transcribed in that language (relevant for code-switched meetings).

The field overrides the saved server language for the ASR of this request in
`transcript`, `transcript_embedding`, and `diarization` mode. In `embedding`
mode it is rejected with HTTP 422 because no ASR runs. The heavy diarization
pipeline never runs in the other modes; their processing is unchanged apart from
the optional language override.

#### Language detection on Cohere (`auto`)

Cohere Transcribe 2.0 picks a language itself when it is not told one, but it
does not report which. When the effective language is `auto` (the request sends
`auto` or no `language`, and the server setting is `auto`) and the admin setting
`cohere_language_detection` is on (default), the server therefore asks the
loaded model for the language before ASR: one encoder pass plus one decoder step
up to the language slot of its prompt, restricted to its 14 language tokens.
Each window is cut to its middle 15 s; windows run in batches of 16. No second
model is involved: `models.asr.language_detection.model` and
`language.detection.model` name `CohereLabs/cohere-transcribe-2.0`. An explicit
language (request or server setting) always wins and runs no detection; Whisper
and Parakeet backends never run it.

The detected languages label the results and cut long files at language changes
as below, but the text is decoded with the model's own detection, so a short
interjection in another language stays in that language. Results report the
detected languages; with detection off they report `auto`.

- `transcript` / `transcript_embedding`: a clip up to 60 s gets one decision
  (one window up to 30 s, two windows pooled for 30-60 s). A longer file is
  detected per speech piece in one batched pass: every Silero speech region the
  superchunking finds is one piece (a region over 30 s in parts of at most
  30 s, cut at the quietest 20 ms within 1 s of the even split). A piece of at
  least 1.5 s is detected on its own; a run of shorter pieces (choppy speech,
  quick back-and-forth) is pooled into one window of up to 8 s of speech within
  25 s, so a file made only of short phrases is still detected. The file's
  duration-weighted majority is the prior. A piece (or pooled run) keeps its
  own result when it is confident (0.5) for the majority language, or reaches
  0.85 for another language; every other one (under 1.5 s of speech, weaker, or
  a doubtful deviation) takes the language of the nearest such piece. The
  superchunks are then cut like the WXC chunks below, so a German sentence
  followed by English is no longer one chunk. Where a
  language change cuts one Silero region, the two chunks touch and are not
  padded into each other (no audio is decoded twice). With a single language
  the chunks are exactly those without detection. The languages are labels:
  the whole request stays one ASR job. A language
  change inside one Silero region of up to 30 s (no pause of at least 0.3 s) is
  not seen.
- `diarization`: the language is decided once per diarization speaker, from up to 30 s
  of that speaker's best clean windows. A speaker with under 1 s of speech or
  below 0.5 confidence takes the majority of the confidently detected speakers,
  else `de`. The speaker's language is the prior for each of its turns: every
  turn ASR sees (gated and merged) of at least 1.5 s is detected on its own in
  the same batched pass (a turn over 30 s in parts, pooled), and takes its own
  language only when that reaches 0.85 confidence and differs from its
  speaker's. This covers a diarization cluster that mixes one speaker with short
  interjections of others in another language, and a speaker who switches for a
  sentence. Shorter or less certain turns keep the speaker's language. The 0.85
  is calibrated on 459 German/English clips of 2-8 s: about 1.3 % of turns in
  the speaker's language would switch wrongly, 86 % of real switches are caught.
  The legacy turn path labels each turn with its turn language. The WXC chunks
  are cut at every language change of the turns, so no ASR chunk mixes two
  languages; a language run with under 0.5 s of speech (a short backchannel,
  diarization jitter) joins its nearer neighbour instead of becoming its own chunk. With
  a single language the chunking is exactly the same as without detection.
- Less than 1 s of audio, or a request while Cohere 2.0 is not loaded (for
  example after a failed load), gives the label `de` (the text is still decoded
  with the model's own detection). A missing model or a runtime failure adds the warning
  `LANGUAGE_DETECTION_UNAVAILABLE` (status `partial`, also on the admin history
  retry); it never fails the request. `/transcribe/` and `/v1/audio/transcriptions`
  have no warnings field and only log it.
- Cost: one batched detection pass per request, none when detection does not
  apply. Its windows grow with the speech: one per speaker plus one per turn of
  at least 1.5 s in diarization, one per piece or pooled run in a long
  transcript. Each window costs an encoder pass of Cohere 2.0 over at most 15 s
  plus one decoder step; an hour of conversation is roughly 1000-2000 windows.
  The time per window has not been measured separately. The GPU lock is
  released every 16 windows.
- Scheduling: a request is one scheduler job whatever its languages (key
  language `auto`), so a bilingual file takes one long-job slot like any other.

Response fields (all additive):

- `models.asr.language`: the request's language label: the explicit language,
  or the dominant detected one by speech seconds. Without detection
  (`cohere_language_detection` off) Cohere reports `auto`.
- `models.asr.language_detection`, only when detection ran:
  `{"model": "CohereLabs/cohere-transcribe-2.0", "source": "detected" | "fallback", "languages": {"en": 42.5, "de": 12.0}}`.
  `languages` are speech seconds per applied language (in diarization a turn
  that took its own language counts for that language); `fallback` means
  nothing could be detected and the label is `de`.
- `result.transcript.language`: the same dominant language.
- `diarization` segments carry `language` and `language_source`. Both are labels,
  not decode prompts. On the legacy turn path `language` is the language decided
  for the segment's turn. In WXC it is the label of the ASR chunk that owns the
  sentence's midpoint; a sentence that spans a chunk seam can hold words of the
  neighbouring chunk's language. `language_source` is `speaker` when that is
  the speaker's language and `turn` when it differs (its turn overrode the
  speaker, or in WXC its chunk carries another language), or `request` /
  `setting` when no detection ran.
- Every `speaker_assignments[]` entry carries `language` and `language_source`
  (`detected`, `majority`, `fallback`, or `request` / `setting` when no
  detection ran). This is the speaker-level decision; single turns of that
  speaker may carry another language (see the segments).
- `timings_ms.language_detection` when detection ran;
  `result.chunking.superchunk_languages` (chunks per language) on the WXC path.

Known limitations: the turn gate's text cleanup removes CJK, kana and Hangul, so
`zh`/`ja`/`ko` diarization text is lossy even when the language is detected
correctly (`transcript` modes are not affected). WXC measures word times for
words in Latin, Cyrillic and Greek letters; numbers and signs get a time next to
their neighbours, and text without any measurable word (Arabic) is spread over
its ~25 s chunk, so its speaker changes are only approximate.
`known_speakers[].language` is not accepted yet; a client-side language hint per
profile is a possible follow-up.

Only `diarization` runs the speaker separation. Recording-level embeddings in
the other modes use VAD, fixed three-second windows, batched inference, quality
weighting, and final L2 normalization. If such a recording contains multiple speakers,
the returned value is intentionally a mixed vector; these modes do not identify people.
Recording-level embeddings accept usable speech windows from 0.5 seconds upward. The
two-second minimum for clean per-speaker windows in `diarization` mode remains unchanged.

All success responses contain `schema_version`, a generated `request_id`, `status`,
`mode`, `audio`, informative `models`, millisecond `timings_ms`, `result`, and
`warnings`. The same request ID is returned in the `X-Request-ID` response header.
`status` is `completed` when there are no warnings and `partial` when usable output has
warnings.

#### Embedding model contract

Every public voice vector, including legacy `voice_vector`, is an L2-normalized 192-D
vector from ReDimNet2-B6 LM `vb2+vox2+cnc2_v0`. The model contract is fixed to:

- official MIT-licensed repository: [PalabraAI/redimnet2](https://github.com/PalabraAI/redimnet2)
- release: `v1.0.0`
- compatible pinned source commit: `2a8d15f65b1dfb5d73fede2f11ee42bcccca3035`
- checkpoint: `b6-vb2+vox2+cnc2_v0-lm.pt`
- checkpoint SHA-256: `287365f6f485b19e65e5176554f8f7123bfa8d85185f3d2c040eab51acec9868`
- sample rate: 16 kHz
- output normalization: L2

There is no model-choice field and no client-managed `embedding_space_id`. The v2 API
is permanently bound to this model space. A future checkpoint/model-space change must
use a new API or embedding version rather than silently changing v2.

Existing 512-D profiles are not compatible. They must be regenerated from reference
audio; neither 512-D legacy vectors nor the former diarization-internal 256-D vectors are accepted as known
profiles.

#### `embedding`

Request:

```bash
curl -sS http://127.0.0.1:7861/v2/audio/process \
  -H "X-API-Key: $WHISPER_API_KEY" \
  -F 'file=@Sprache.m4a' \
  -F 'request={"schema_version":"2.0","mode":"embedding"};type=application/json'
```

Response (the vector is shortened here only for readability; the real array always has
192 values):

```json
{
  "schema_version": "2.0",
  "request_id": "c921f58d32894484b44699e24fccdf28",
  "status": "completed",
  "mode": "embedding",
  "audio": { "duration_ms": 12840 },
  "models": {
    "embedding": {
      "id": "ReDimNet2-B6",
      "variant": "vb2+vox2+cnc2_v0-lm",
      "release": "v1.0.0",
      "source_commit": "2a8d15f65b1dfb5d73fede2f11ee42bcccca3035",
      "checkpoint_sha256": "287365f6f485b19e65e5176554f8f7123bfa8d85185f3d2c040eab51acec9868",
      "dimension": 192,
      "normalization": "l2",
      "sample_rate": 16000
    }
  },
  "timings_ms": { "decode": 93, "embedding": 217, "total": 314 },
  "result": { "embedding": { "vector": [0.0123, -0.0441, 0.0317] } },
  "warnings": []
}
```

#### `transcript`

Request:

```bash
curl -sS http://127.0.0.1:7861/v2/audio/process \
  -H "X-API-Key: $WHISPER_API_KEY" \
  -F 'file=@Sprache.m4a' \
  -F 'request={"schema_version":"2.0","mode":"transcript"};type=application/json'
```

Mode-specific result:

```json
{
  "transcript": { "text": "Hallo Welt." }
}
```

The full response wraps this object in the common success envelope and identifies the
active ASR model in `models.asr.id`.

#### `transcript` mit `speaker_turns` (Live-Sprecher)

Vertrag mit Genesis3 (docs/243 §8.8). Nur wenn `GET /v2/capabilities` `speaker_turns.supported: true` meldet. Hier der
Abschnitt eines laufenden Meetings; fuer ein Stueck Stimmeingabe siehe
[`transcript_embedding` mit `speaker_turns`](#transcript_embedding-mit-speaker_turns-wer-redet-dazwischen). Der Server
ist zustandslos: der Client schickt je Abschnitt die laufenden Sprecher-Zentroide seiner Aufnahme mit.

```json
{
  "schema_version": "2.0",
  "mode": "transcript",
  "speaker_turns": {
    "known_speakers": [{ "id": "s1", "vector": [0.01, "... 192 Werte"], "weight": 12.4 }]
  }
}
```

- `known_speakers`: hoechstens 16 Eintraege, je `id` (nicht leerer Text, hoechstens 64 Zeichen, eindeutig, nicht mit
  `new:` beginnend), `vector` (genau 192 endliche Zahlen, kein Nullvektor; der Server normiert ihn) und optional
  `weight` (positive Zahl, Stuetzsekunden). Leere Liste erlaubt.
- Ungueltig, in einem anderen Modus oder nicht angeboten (Schalter aus, kein seg-3.0-Checkpoint, kein lokaler
  MMS_FA-Checkpoint fuer die Wortzeiten) ist
  `422 INVALID_REQUEST` mit `error.details.field = "request.speaker_turns"` (bei "nicht angeboten" zusaetzlich
  `reason: "not_supported"`), immer vor dem Dekodieren des Audios. Der Genesis3-Client schickt dann genau einmal ohne
  das Feld.
- `embedding` und `diarization` kennen das Feld nicht (422), `transcript_embedding` nur, wenn
  `speaker_turns.modes` ihn nennt (aeltere Server: 422).

Ergebnis: `result.transcript` wie ohne das Feld, dazu

```json
{
  "speaker_turns": [
    { "start_ms": 0, "end_ms": 4020, "text": "Guten Morgen.", "speaker_ref": "s1", "cos": 0.91,
      "vector": [0.02, "... 192 Werte"], "support_s": 3.86 },
    { "start_ms": 4980, "end_ms": 9600, "text": "Hallo zusammen.", "speaker_ref": "new:1", "cos": 0.88,
      "vector": [-0.01, "... 192 Werte"], "support_s": 4.4 }
  ]
}
```

- `speaker_ref`: eine gesendete `id` (bekannt ab cos 0,6 zum Zentroid) oder `new:1`, `new:2` ... fuer neue Stimmen
  dieses Abschnitts. `vector` ist der L2-normierte Mittelwert der Fenster des Turns, `cos` seine Naehe zum Zustand,
  `support_s` die Sprechsekunden. `speaker_ref`, `vector` und `cos` sind `null`, wenn der Abschnitt fuer kein
  Embedding-Fenster reicht oder Woerter ausserhalb jeder erkannten Sprache liegen (ein Turn ohne Sprecherdaten).
  Ein Turn eines bekannten Sprechers, in den kein ganzes Fenster passt (kurzer Einwurf unter rund 1,5 s), behaelt
  seine `speaker_ref`, hat aber `vector` und `cos` `null`: sein Zustand ist der gesendete Zentroid, gemessen wurde
  nichts. Ein kurzer Turn einer neuen Stimme traegt deren im Abschnitt gemessenen Zentroid.
- `text`: die ASR-Woerter, deren Mitte im Turn liegt (sonst der naechste Turn). Die Wortzeiten kommen aus einer
  MMS_FA-Zwangsausrichtung (der WXC-Aligner) des ganzen Transkripts ueber den ganzen Abschnitt, auch fuer kyrillische
  und griechische Woerter; Zahlen, Zeichen und andere Schriften bekommen eine Zeit neben ihrem Nachbarwort. Hoechstens
  64 Turns.
- Ablauf: ASR und Sprecherteil laufen parallel und stehen beide an derselben GPU-Sperre an. Sprecherteil = seg-3.0 auf
  dem Abschnitt (Sprachmaske), ReDimNet2-Fenster 1,5 s (Schritt 0,5 s) und 3 s (Schritt 1,0 s) in Server-Batches
  <= 8. Welche Fenster gerechnet werden, entscheidet wie im Bench Silero (p > 0,5 je 512 Samples, mindestens 30 %
  des Fensters; rund 70 ms CPU je Abschnitt, parallel zu seg-3.0); ohne lokale Silero-Kopie (sie wird nie geladen)
  oder bei einem Silero-Fehler nimmt die seg-3.0-Maske ihren Platz ein (auf den Bench-Abschnitten rund 2 % andere
  Fenster, nicht nachgemessen). Eingefrorene Logik: jeder bekannte Zentroid ist ein Viterbi-Zustand, bekannt ab cos 0,6, AHC 0,4 innerhalb
  des Abschnitts, neue Stimme ab 1 s Stuetze, Wechselstrafe 3, Turns unter 0,5 s Sprache werden eingegliedert.
- Teilerfolg statt Fehler: scheitert der Sprecherteil (`SPEAKER_TURNS_UNAVAILABLE`), ist das Audio laenger als 60 s
  (`SPEAKER_TURNS_AUDIO_TOO_LONG`), ist `result.speaker_turns` `null`; liefert die Ausrichtung keine Wortzeiten
  (`SPEAKER_TURNS_WORDS_UNALIGNED`, z. B. Text nur aus Zahlen oder in arabischer Schrift, oder der MMS_FA-Checkpoint fehlt
  inzwischen lokal: dann wird er nicht geladen und schon gar nicht heruntergeladen), haben die Turns leeren `text`. In allen
  Faellen bleibt `result.transcript.text`, `status` ist `partial`; Genesis3 nimmt dann den Abschnitt als eine Zeile.
- `models` nennt zusaetzlich `embedding` (ReDimNet2-B6) und `segmentation` (`pyannote/segmentation-3.0`),
  `timings_ms` zusaetzlich `speaker_turns` (Segmentierung, Fenster, Logik) und `alignment`.
- Messung (Forschungsbench, Live-Schnitt von Genesis3 04a7cbe07, 3520 Abschnitte, Median 8,5 s; DER ohne Collar mit
  Overlap): gehaltene AMI-Meetings DER 27,3 % / Verwechslung 3,2 % (Schritt 0,5/1,0 s) gegen 35,2 % / 10,6 % der
  bisherigen Bruecke ueber `transcript_embedding`; synthetische Meetings Verwechslung 0,8-1,8 % (Bench-Schritt 0,25/0,5 s). Der CPU-Teil ist
  bitgleich zum Prototyp (3520 von 3520 Abschnitten).
- Kosten je Abschnitt (RTX 2070S, Bench): Fenster-Embeddings Median 197 ms, p99 326 ms; seg-3.0 Median 13 ms; dazu
  die MMS_FA-Ausrichtung und die CPU-Logik (wenige ms). Mit eingeschaltetem `speaker_turns` laedt der Server MMS_FA
  beim Start (aus lokalen Dateien): rund 0,6 GB FP16 bleiben dauerhaft auf `local_gpu_device`, dazu die
  Aktivierungen der Ausrichtung je Abschnitt. Das ist dasselbe Modell, das WXC-Diarisierung ohnehin nutzt.
- Grenzen: Overlap gibt jedem Frame nur einen Sprecher, der zweite Sprecher im Overlap fehlt in den Turns (AMI: 13,7 %
  der Referenz-Sprechzeit). Ein Abschnitt mit zu wenig Sprache fuer ein 1,5-s-Fenster bekommt einen Turn ohne Sprecher. Das Feld ist fuer Live-Abschnitte
  (Genesis3 schneidet bei 15 s) gedacht; lange Dateien gehoeren in den Modus `diarization`.

#### `transcript_embedding`

Request:

```bash
curl -sS http://127.0.0.1:7861/v2/audio/process \
  -H "X-API-Key: $WHISPER_API_KEY" \
  -F 'file=@Sprache.m4a' \
  -F 'request={"schema_version":"2.0","mode":"transcript_embedding"};type=application/json'
```

Mode-specific result (vector shortened in this documentation):

```json
{
  "transcript": { "text": "Hallo Welt." },
  "embedding": { "vector": [0.0123, -0.0441, 0.0317] }
}
```

ASR is completed before the recording-level embedding is generated. If all candidate
windows are too short or fail the loudness, clipping, or finite-sample checks, the route
still returns HTTP 200 with the transcript intact:

```json
{
  "status": "partial",
  "result": {
    "transcript": { "text": "Hallo Welt." },
    "embedding": null
  },
  "warnings": [
    {
      "code": "VOICE_EMBEDDING_UNAVAILABLE",
      "message": "Keine qualitativ geeigneten Sprachfenster fuer ein Stimmembedding gefunden."
    }
  ]
}
```

The pure `embedding` mode continues to return HTTP 422 when no embedding can be created,
because that mode has no independent transcript result to preserve.

#### `transcript_embedding` mit `speaker_turns` (wer redet dazwischen)

Fuer ein Stueck Stimmeingabe (ein Satz oder mehrere, an Pausen geschnitten). Redet jemand ohne Pause dazwischen, steckt
er im selben Stueck, und ein einziger Abdruck gibt seinen Worten den Namen des anderen. Mit dem Feld sagt der Server
zusaetzlich, welcher Teil des Stuecks von wem ist. Nur wenn `speaker_turns.modes` in `GET /v2/capabilities`
`transcript_embedding` nennt; sonst `422 INVALID_REQUEST` mit `error.details.field = "request.speaker_turns"`, und der
Client schickt dasselbe Stueck ohne das Feld.

Anfrage und `result.speaker_turns` haben dieselbe Form wie oben, `result.transcript` und `result.embedding` sind
dieselben wie ohne das Feld.

- `known_speakers`: die Stimmen des Gespraechs, je ein Vektor, ob mit Profil oder nur gehoert, hoechstens 16. Am besten
  der laufende Mittelwert der Stimme in diesem Gespraech, am Anfang der Mittelwert ihres Profils. Der Server behaelt
  nichts. Ohne bekannte Stimme gibt es immer genau einen Turn `new:1`, auch wenn mehrere reden.
- Erst grob, dann fein: 1,5-s-Fenster alle 0,75 s werden mit der bekannten Stimme verglichen, zu der das ganze Stueck am
  besten passt. Liegen alle nah an ihr (Kosinus ab 0,6, und an keiner anderen bekannten naeher) oder alle weit weg (bis
  0,4), ist das Stueck ein Turn und es wird nichts weiter gerechnet. Nur um auffaellige Stellen herum folgen
  0,75-s-Fenster alle 0,25 s, und je 20 ms wird entschieden.
- `speaker_ref`: eine gesendete `id` oder `new:1`, `new:2` ... Ein `new:k` mit `vector` ist weder die Hauptstimme noch
  eine andere gesendete; wer ein Profil mit mehreren Aufnahmen hat, vergleicht `vector` selbst noch einmal damit. In
  einen Teil unter rund einer Sekunde passt oft kein ganzes Fenster, dann sind `vector` und `cos` `null`: die Hauptstimme
  behaelt ihre `id`, jeder andere Teil bekommt ein eigenes `new:k`, das nur "nicht die Hauptstimme" heisst und auch eine
  gesendete Stimme sein kann.
- `text`: bei einem Turn der ganze Text, unveraendert und ohne Ausrichtung. Bei mehreren kommen die Worte wie oben ueber
  MMS_FA zu ihren Turns; gelingt das nicht (`SPEAKER_TURNS_WORDS_UNALIGNED`), ist `text` ueberall leer.
- Der Text und der Abdruck haengen nie an den Turns: scheitern sie (`SPEAKER_TURNS_UNAVAILABLE`) oder ist das Stueck
  laenger als 60 s (`SPEAKER_TURNS_AUDIO_TOO_LONG`), ist nur `speaker_turns` `null`. Ohne Abdruck
  (`VOICE_EMBEDDING_UNAVAILABLE`, zu wenig Sprache) gibt es auch keine Turns.
- Messung (ganze Bibliothek je Gespraech, Client mit laufenden Mittelwerten; Anteil der Sprechzeit bekannter Stimmen).
  "Dazwischen" ist jeder Beitrag ab 0,3 s, der nicht der Hauptstimme des Stuecks gehoert:

| | oeffentliche Aufnahmen, ein Abdruck | mit Turns | eigene Gespraeche, ein Abdruck | mit Turns |
|---|---|---|---|---|
| richtiger Name | 81,8 % | 95,2 % | 92,6 % | 97,6 % |
| falscher Name | 12,1 % | 1,9 % | 3,5 % | 0,4 % |
| Dazwischen unter dem Namen der Hauptstimme | 79,2 % | 9,8 % | 75,1 % | 8,9 % |
| Stimme ohne Profil unter einem Namen | 25,6 % | 5,2 % | 38,7 % | 4,6 % |
| Worte einer Stimme verloren, die allein spricht | 4,2 % | 1,4 % | 2,5 % | 0,9 % |

- Kosten: 66 grobe Fenster je Minute Sprache und im Mittel 47 feine, die nur in etwa jedem dritten Stueck. Die Worte
  werden nur ausgerichtet, wenn mehr als eine Stimme gefunden wurde.
- Dasselbe "erst grob, dann fein" bringt Meetings (`diarization`) nichts: dort laeuft die feinste Stufe schon nur bei
  Bedarf. Auch die mittlere nur bei Bedarf zu rechnen, spart rund ein Zehntel der Karte und hebt die Fehlerrate von
  11,81 auf 11,89 % (111 oeffentliche Aufnahmen), in einzelnen um mehr als einen Punkt.

#### `diarization` request

The optional `diarization` object accepts:

- `expected_speakers`: exact speaker count for the diarization, integer `1..64`
- `known_speakers`: at most 64 profiles; each has a unique non-empty `id` (at most 128 UTF-8 bytes) and one or more `embeddings`; defaults to `[]`
- `speaker_refinement`: `off`, `shadow`, or `conservative`; defaults to `off`
- `unknown_speaker_audio`: JSON boolean; defaults to `false`

These last two fields are independent result enhancements. Their defaults do not disable
the diarization: every `mode: "diarization"` request still runs the speaker separation.
`speaker_refinement: "off"` disables only the additional ReDimNet label-correction pass,
while `unknown_speaker_audio: false` disables only the MP3 listening references. Values
such as `"true"`, `1`, or `null` are not accepted for the boolean field.

Every supplied embedding must contain exactly 192 finite numeric values and have a
non-zero norm. The server normalizes valid inputs before comparison. Duplicate IDs,
empty embedding lists, NaN/infinity, null vectors, 512-D vectors, and 256-D vectors are
HTTP 422 errors. Profile count and vectors are otherwise bounded by the 16 MiB request
JSON limit.

`expected_speakers` is the exact count passed to the diarization. If omitted, it chooses the count
automatically; the number of known profiles becomes only the minimum speaker count.
Consequently `expected_speakers`, when supplied, cannot be lower than the number of
known profiles. A supplied profile is a client assertion that the person occurs in the
recording, but weak matching evidence is still never forced.

Example request JSON (`vector-...` denotes an actual array of exactly 192 numbers):

```json
{
  "schema_version": "2.0",
  "mode": "diarization",
  "diarization": {
    "expected_speakers": 5,
    "speaker_refinement": "conservative",
    "unknown_speaker_audio": true,
    "known_speakers": [
      {
        "id": "person-17",
        "embeddings": [
          ["vector-192-values-from-ReDimNet2"]
        ]
      }
    ]
  }
}
```

Copy-paste call with an exact count and no known profiles:

```bash
curl -sS http://127.0.0.1:7861/v2/audio/process \
  -H "X-API-Key: $WHISPER_API_KEY" \
  -F 'file=@meeting.m4a' \
  -F 'request={"schema_version":"2.0","mode":"diarization","diarization":{"expected_speakers":5,"known_speakers":[]}};type=application/json'
```

Copy-paste call that also requests conservative label refinement and MP3 references for
unknown/unresolved speakers:

```bash
curl -sS http://127.0.0.1:7861/v2/audio/process \
  -H "X-API-Key: $WHISPER_API_KEY" \
  -F 'file=@meeting.m4a' \
  -F 'request={"schema_version":"2.0","mode":"diarization","diarization":{"expected_speakers":5,"known_speakers":[],"speaker_refinement":"conservative","unknown_speaker_audio":true}};type=application/json'
```

To send real profiles, save valid JSON containing full 192-value arrays as
`diarization-request.json` and send it as a form part:

```bash
curl -sS http://127.0.0.1:7861/v2/audio/process \
  -H "X-API-Key: $WHISPER_API_KEY" \
  -F 'file=@meeting.m4a' \
  -F 'request=@diarization-request.json;type=application/json'
```

The server diarizes the decoded audio in this process (no external service): pyannote
segmentation-3.0 gives the per-frame speech/overlap count, ReDimNet2-B6 windows are
clustered and resegmented ("V5-fast", see the admin settings notes below). The diarization
supplies standard turns, exclusive turns, and overlap intervals in the payload shape of the
former G3_DIA `/v2/diarize` (`models.diarization` = `{"id": "g3-whisper/seg3-redimnet2-v4",
"engine": "local", "segmentation": ..., "window_filter": "silero"}`). Without a usable
segmentation-3.0 checkpoint the request answers `503 MODEL_UNAVAILABLE`. Exclusive turns drive ASR. ReDimNet speaker vectors are
created only from non-overlapping speech after a 200 ms boundary margin, a minimum two
seconds of clean speech, three-second target windows, and loudness/clipping/finite-value
quality checks.

All valid candidate windows participate. Cosine components and iterative median/MAD
filtering remove near duplicates and outliers. Starting thresholds are component cosine `0.45`, dominant-component share
`0.60`, profile cosine `0.60`, support `0.60`, and stability margin `0.04`. Hungarian
matching enforces a global one-to-one assignment. Quality is one of `ready`,
`low_support`, `mixed_cluster`, or `insufficient_clean_speech`.

When refinement is `shadow` or `conservative`, the server evaluates the original,
unmerged exclusive diarization turns after the ReDimNet clouds have been computed and before
ASR. It reuses those vectors; no second model inference occurs. `shadow` only reports
high-confidence proposals. `conservative` applies whole-turn proposals synchronously,
rebuilds the clouds from the same vectors, and accepts the pass only if speaker-count,
seed, cloud-quality, timeline, and moved-duration invariants remain valid. Otherwise all
label changes are rolled back. Known profiles are matched only after this step and cannot
steer it. Cohere transcription itself is unchanged; this feature adds no glossary,
hotword, vocabulary, or prompt-biasing behavior.

If `unknown_speaker_audio` is `true`, the server can add a listening reference to every
eligible `unknown` or `unresolved` speaker after final refinement and profile matching.
Selection is restricted to timed, non-stitched final cloud inliers with quality at least
`0.60`. Every source snippet is a contiguous run of at least five seconds. Runs are ranked
by cosine centrality to the final speaker prototype and concatenated, in source-time
order, to at most 30 seconds. The result is a 16 kHz mono MP3 at 64 kbit/s. Known speakers
never receive a listening reference.

#### `diarization` response

Each transcript segment contains:

- `start_ms`, `end_ms`
- assigned `speaker_id`
- original `diarization_speaker_id`
- effective `refined_diarization_speaker_id` when refinement was requested
- `speaker_kind`: `known`, `unknown`, or `unresolved`
- `text`
- `overlap`

Known matches use the supplied profile ID. Unknown and unresolved speakers retain a
stable diarization-derived ID and return their cleaned vector collection for later enrollment.
Each such collection contains at most 64 entries: one `prototype`, followed by at most
63 diverse time-coded `representative` entries. The cap and representative selection
are deterministic.

`diarization_speaker_id` is immutable provenance from the diarization. When refinement is enabled,
`refined_diarization_speaker_id` is the label used for final cloud/profile assignment; it
equals the original label for unchanged, shadowed, or rolled-back turns. A known match can
then replace the public `speaker_id` with the client-supplied profile ID without changing
either provenance field.

Enabled refinement adds `result.speaker_refinement` and
`timings_ms.speaker_refinement`. Its status is `not_needed`, `shadow`, `applied`, or
`rejected`. Diagnostics include eligible-window/proposal counts, applied count, moved
duration, processing time, rollback reason, and at most 100 evidence-bearing changes;
`changes_truncated` reports whether more existed. Every change states whether it was
actually applied.

An eligible unidentified speaker receives an `audio` object next to its embeddings:

- `mime_type`: always `audio/mpeg`
- `encoding`: always `base64`
- `data`: raw base64 MP3 bytes, without a `data:` URL prefix
- `duration_ms`: duration of the concatenated listening reference, at most `30000`
- `snippets`: original `start_ms`, `end_ms`, `duration_ms`, and prototype `centrality`
  for every source excerpt; every excerpt is at least `5000` ms

The same schema is used in both `unknown_speakers` and `unresolved_speakers`. The field is
omitted when it was not requested or no safe source run exists; vectors remain available.

Abridged response example (all vectors are shortened in this documentation):

```json
{
  "schema_version": "2.0",
  "request_id": "f17f383a917a4a9eac066d79f001f2cc",
  "status": "partial",
  "mode": "diarization",
  "audio": { "duration_ms": 90421 },
  "models": {
    "asr": { "id": "CohereLabs/cohere-transcribe-2.0" },
    "diarization": { "id": "pyannote/speaker-diarization-community-1" },
    "embedding": { "id": "ReDimNet2-B6", "dimension": 192, "normalization": "l2" }
  },
  "timings_ms": {
    "decode": 128,
    "diarization": 2100,
    "speaker_refinement": 180,
    "transcription": 3310,
    "embedding": 483,
    "unknown_speaker_audio": 42,
    "total": 6250
  },
  "result": {
    "transcript": {
      "text": "Guten Morgen. Hallo zusammen.",
      "segments": [
        {
          "index": 0,
          "start_ms": 440,
          "end_ms": 3120,
          "speaker_id": "person-17",
          "diarization_speaker_id": "SPEAKER_00",
          "speaker_kind": "known",
          "text": "Guten Morgen.",
          "overlap": false
        },
        {
          "index": 1,
          "start_ms": 3310,
          "end_ms": 5900,
          "speaker_id": "SPEAKER_04",
          "diarization_speaker_id": "SPEAKER_03",
          "refined_diarization_speaker_id": "SPEAKER_04",
          "speaker_kind": "unknown",
          "text": "Hallo zusammen.",
          "overlap": false
        }
      ]
    },
    "speaker_counts": {
      "expected": 5,
      "detected": 5,
      "known_provided": 4,
      "known_assigned": 4,
      "unknown": 1,
      "unresolved": 0
    },
    "speaker_assignments": [
      {
        "diarization_speaker_id": "SPEAKER_00",
        "speaker_id": "person-17",
        "kind": "known",
        "embedding_status": "ready",
        "cosine_similarity": 0.812,
        "support": 0.91,
        "stability_margin": 0.15
      }
    ],
    "unknown_speakers": [
      {
        "speaker_id": "SPEAKER_04",
        "diarization_speaker_id": "SPEAKER_04",
        "speaker_kind": "unknown",
        "embedding_status": "ready",
        "embeddings": [
          { "kind": "prototype", "vector": [0.03, -0.01, 0.04] },
          {
            "kind": "representative",
            "start_ms": 3310,
            "end_ms": 5900,
            "clean_duration_seconds": 2.59,
            "quality": 0.94,
            "stitched": false,
            "vector": [0.02, -0.02, 0.05]
          }
        ],
        "embeddings_truncated": false,
        "candidate_count": 3,
        "retained_count": 3,
        "discarded_outliers": 0,
        "purity": 1.0,
        "audio": {
          "mime_type": "audio/mpeg",
          "encoding": "base64",
          "data": "SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjYwLjE2LjEwMA...",
          "duration_ms": 6000,
          "snippets": [
            {
              "start_ms": 12000,
              "end_ms": 18000,
              "duration_ms": 6000,
              "centrality": 0.934121
            }
          ]
        }
      }
    ],
    "unresolved_speakers": [],
    "unresolved_known_speakers": [],
    "speaker_refinement": {
      "mode": "conservative",
      "status": "applied",
      "eligible_windows": 120,
      "proposed_turns": 1,
      "applied_turns": 1,
      "reassigned_duration_ms": 2590,
      "processing_ms": 180,
      "rollback_reason": null,
      "changes_truncated": false,
      "changes": [
        {
          "turn_index": 1,
          "start_ms": 3310,
          "end_ms": 5900,
          "from_speaker_id": "SPEAKER_03",
          "to_speaker_id": "SPEAKER_04",
          "supporting_windows": 1,
          "evidence_duration_ms": 2590,
          "evidence_coverage": 1.0,
          "weighted_vote_share": 1.0,
          "target_cosine": 0.81,
          "own_cosine": 0.49,
          "similarity_gain": 0.32,
          "runner_up_margin": 0.18,
          "short_turn_exception": true,
          "applied": true
        }
      ]
    }
  },
  "warnings": [
    {
      "code": "SPEAKER_EMBEDDING_QUALITY",
      "speaker_id": "SPEAKER_03",
      "status": "low_support"
    }
  ]
}
```

MP3 generation is best-effort. `UNKNOWN_SPEAKER_AUDIO_UNAVAILABLE` lists unidentified
public speaker IDs for which no qualifying five-second source run existed.
`UNKNOWN_SPEAKER_AUDIO_ENCODING_FAILED` indicates that local ffmpeg MP3 encoding failed.
Both warnings leave transcript and embedding data intact. When encoding was attempted,
its wall time is exposed as `timings_ms.unknown_speaker_audio`.

Both request fields are additive and default to the previous behavior. Omitting them
keeps transcript/embedding response shapes unchanged: no refinement object, no refined
label, and no embedded MP3. Existing `/transcribe/` and `/v1/audio/transcriptions`
interfaces are unaffected.

#### `diarization` with `session`: a recording that is still running

`request.session` sends a recording piece by piece while it is still being made. Every answer is the ordinary
`diarization` result for everything received so far; the service only computes what is new. The answer to the last piece
(`final: true`) comes from the same code and the same inputs as one request over the whole recording. Single words can
differ, because the speech model gets its chunks in other batches: measured on recordings of up to 2.3 hours, 0.0 to 0.3 %
of the words, and at least 99.6 % of the speaking time with the same speaker. Finished files keep going in one request
without `session`.

```json
{
  "schema_version": "2.0",
  "mode": "diarization",
  "diarization": { "known_speakers": [], "speaker_refinement": "conservative" },
  "session": { "id": "0b6f4c1e5d3a4a5c9a41d2f07b8e6c13", "offset_samples": 480000, "final": false }
}
```

- `id`: 32 to 64 characters `A-Z a-z 0-9 _ -`, chosen by the client, new and random for every recording. It belongs to
  the API key it was first used with.
- `offset_samples` (default `0`): where this piece starts in the recording, in samples at 16 kHz. `0` starts a session.
- `final` (default `false`): the recording is complete with this piece.
- `file`: only the new piece, as WAV, FLAC or Ogg Opus with 16 kHz (`422` otherwise: converting would shift the samples
  at every seam, and MP3 or Vorbis would start anew at every one). Stereo is mixed to mono like any upload. A `final`
  piece may be empty (a WAV without samples).
- Every other field of a `diarization` request is allowed and may change from piece to piece (a speaker who was given a
  name meanwhile). The answer to the last piece follows what that request says. How many speakers there are
  (`expected_speakers`, or as many as `known_speakers`) counts only with the last piece: before it, some of them may not
  have spoken yet.
- Before the last piece an unknown voice carries one vector (`kind: "prototype"`), the last answer carries all of them.

The answer carries `session` next to `result`:

```json
"session": {
  "id": "0b6f4c1e5d3a4a5c9a41d2f07b8e6c13", "samples": 640000, "final": false, "new_ms": 10000, "light": false,
  "computed": { "seg": 10, "s3.0": 20, "asr": 1 }, "remembered": { "seg": 20, "s3.0": 55, "asr": 1 }, "bytes": 4100000
}
```

- `samples` is the `offset_samples` of the next piece. `new_ms` is the audio no answer had covered before, i.e. what
  this request is measured and logged with.
- `light: true`: only the last five minutes were sorted again. `computed` and `remembered` count model results;
  `bytes` is the memory the session holds.

What a client has to know:

- Earlier sentences may still change: more context corrects a word or a speaker. Replace the whole transcript with every
  answer. Speaker ids are numbered anew in every answer; a client that shows names keeps them by comparing the speaking
  times with the answer before.
- One piece at a time per recording; a second one waits for the first.
- A piece may be sent again when its answer got lost: what the session already has is skipped. The answer to the last
  piece can be asked for again for five minutes, with the last piece or an empty one.
- `409 SESSION_GAP` with `error.details.samples`: go on from there. `0` means that nothing is known here (the service was
  restarted, or no piece came for 30 minutes, five when the memory is needed for others): send the recording from its
  start, in one piece or several. Also when a repeated part is not what the session has. So a client keeps the whole
  recording until it has the last answer.
- `503 SESSION_LIMIT` (`retryable: true`): no memory for a new recording or for more of this one right now. The `final`
  piece of a known recording is always accepted.
- `413 SESSION_TOO_LONG`: more than eight hours (`max_seconds`).
- Longer pieces cost less, shorter ones show more: about 12 to 20 s, cut where nobody speaks, suits a live view, 60 s a
  recording nobody watches.
- The recording stays in the memory of the service until five minutes after the last piece, never on its disk (only an
  upload of more than 64 MiB passes through a temporary file, like any other). The history gets one entry, with the last
  piece and the time all of them took.

**Opus.** A piece encoded on its own starts wrong, because an Opus decoder needs the packets before. Cut the pieces from
the packets of ONE continuous encoder instead (16 kHz mono, 20 ms packets, for example 64 kbit/s). Each piece is an Ogg
Opus file of its own:

1. It starts with the packets of the 400 ms (`opus_pre_roll_ms`, 20 packets) before its first sample, as far as there are
   any, followed by the packets that hold its samples. The encoder runs ahead by its lookahead (104 samples with libopus
   at 16 kHz), so sample `n` of the recording is at `n + 104` of the decoder's output.
2. The pre-skip in its `OpusHead` covers everything before its first sample: pre-roll plus lookahead, in samples at
   48 kHz. The input sample rate in `OpusHead` is 16000; the service decodes at that rate.
3. Granule positions start at 0 in every piece. The last page ends at pre-skip + 3 x the samples of the piece.

Then the decoded pieces are the samples of the uncut stream. `offset_samples` never counts the pre-roll.

#### v2 errors

Errors use the same schema/version/request ID but `status: "failed"`:

```json
{
  "schema_version": "2.0",
  "request_id": "c8105099563840e28ee7ceba8dab6db8",
  "status": "failed",
  "mode": "diarization",
  "models": {},
  "timings_ms": { "total": 2 },
  "result": null,
  "warnings": [],
  "error": {
    "code": "INVALID_REQUEST",
    "message": "Embedding muss genau 192 Werte enthalten.",
    "retryable": false
  }
}
```

`mode` is `null` when validation fails before a valid mode can be established; the
remaining envelope fields are still present.

Relevant status codes:

- `400`: missing multipart parts, invalid JSON, or audio decode failure
- `401`: missing/invalid Whisper client API key after public API protection is enabled
- `409`: `SESSION_GAP`, the piece does not continue the running recording (`details.samples`: go on from there)
- `413`: `request` JSON exceeds 16 MiB; `SESSION_TOO_LONG` for a running recording of more than eight hours
- `422`: invalid schema/mode, IDs, counts, profile vectors, or insufficient usable speech; `MODEL_NOT_LOADED` for a `request.model` this server does not serve (`details.loaded_models` lists the served ids)
- `503`: a required local model is unavailable (`MODEL_UNAVAILABLE`, `retryable: false`); for a `diarization` request also when no seg-3.0 checkpoint can be loaded; `SESSION_LIMIT` (`retryable: true`) when too many recordings run at once
- `500`: unexpected local processing failure

The former G3_DIA error codes (`DIA_NOT_CONFIGURED`, `DIA_AUTH_FAILED`,
`DIA_UPSTREAM_ERROR`, `DIA_INVALID_RESPONSE`, `DIA_TIMEOUT`, HTTP 502/504) no longer occur:
the diarization runs in this process. Secrets are never included in error bodies or logs.

#### Repetition filtering

Exact consecutive repetition filtering is enabled by default on this route whenever the
mode produces text. It is also enabled on legacy `/transcribe/`, OpenAI-compatible
`/v1/audio/transcriptions`, and the admin benchmark. Single-token patterns collapse
from five repetitions; 2-32-token patterns collapse from three repetitions. Matching is
Unicode token based, case-insensitive, whitespace/terminal-punctuation insensitive, and
never fuzzy. Each run is reduced to its first original occurrence without response
metadata or markers. Diarization applies it only inside each speaker turn. Inside a
hyphen-joined word (`M-U-T-S-S-S-…`, `ja-ja-ja-ja-ja`) the parts are compared with the
same thresholds, so a loop glued together with hyphens collapses as well; apostrophe
words such as `geht's` stay one part, and dangling hyphens after a cut-off loop are
dropped (`M-U-T-S-S-S-S-S-S-` → `M-U-T-S`) unless they lead straight into the next
word (`ja-ja-ja-ja-ja--Sache` → `ja--Sache`).

Opt out for one request with:

```http
X-G3-Repetition-Filter: off
```

### `GET /v2/capabilities`

Purpose:

- tells a client what the service does right now, without sending audio
- needs no API key, like `GET /v1/models`, and returns no secret

Response shape:

```json
{
  "schema_version": "2.0",
  "service": "asr",
  "model": {
    "id": "CohereLabs/cohere-transcribe-2.0",
    "label": "Cohere Transcribe 2.0 (2B)",
    "backend": "cohere_transcribe_v2",
    "loaded": true
  },
  "models": [
    {
      "id": "CohereLabs/cohere-transcribe-2.0",
      "label": "Cohere Transcribe 2.0 (2B)",
      "backend": "cohere_transcribe_v2",
      "loaded": true,
      "default": true,
      "languages": ["de", "en", "fr", "it", "es", "pt", "el", "nl", "pl", "ar", "vi", "zh", "ja", "ko"]
    },
    {
      "id": "openai/whisper-large-v3-turbo",
      "label": "Whisper Large v3 Turbo",
      "backend": "whisper",
      "loaded": true,
      "default": false,
      "languages": ["de", "en", "fr", "it", "es", "pt", "el", "nl", "pl", "ar", "vi", "zh", "ja", "ko", "uk"]
    }
  ],
  "language": {
    "configured": "auto",
    "effective": "auto",
    "applied": true,
    "detection": { "enabled": true, "model": "CohereLabs/cohere-transcribe-2.0", "loaded": true },
    "options": ["auto", "de", "en"]
  },
  "modes": ["embedding", "transcript", "transcript_embedding", "diarization"],
  "embedding": { "id": "ReDimNet2-B6" },
  "diarization": { "configured": true, "engine": "local", "model": "g3-whisper/seg3-redimnet2-v4" },
  "speaker_turns": { "supported": true, "embedding_model": "ReDimNet2-B6", "dimension": 192, "max_known_speakers": 16,
    "modes": ["transcript", "transcript_embedding"] },
  "progress": { "supported": true, "header": "X-Progress-ID", "path": "/v2/progress/{progress_id}", "ttl_seconds": 285 },
  "session": {
    "supported": true, "mode": "diarization", "sample_rate": 16000, "formats": ["wav", "flac", "ogg/opus"],
    "opus_pre_roll_ms": 400, "max_seconds": 28800, "idle_seconds": 1800
  }
}
```

Notes:

- `model` is the default model (what every request without `request.model` runs on). `loaded` is false while it is not resident (still loading, failed load); the next request then loads it.
- `models` lists every served model (`loaded_models`), the default first with `default: true`. `loaded` is whether it is resident now, `languages` the explicit languages it can transcribe. A client may send one of these ids as `request.model`; no other model is ever loaded for a request.
- `language.effective` is the language the model runs with, always the configured value: `auto` stays `auto` on every model (Whisper and Cohere 2.0 identify the language themselves, with Cohere's language detection on or off). `de` is only the fallback of Cohere's language labels when detection is on but cannot run.
- `language.detection` describes the Cohere language detection: the admin switch, the detecting model (Cohere 2.0 itself) and whether it is resident, i.e. whether Cohere 2.0 is the loaded ASR model.
- `language.applied` is false on Parakeet: that engine detects the language itself and ignores the setting and a v2 `language`.
- `language.options` is `auto` plus the languages of the default model, i.e. what a request without `request.model` may send (with Cohere 2.0 as default the same list as before). The lists of the other served models are in `models[].languages`.
- `diarization.configured`: ein seg-3.0-Checkpoint ist vorhanden und sein letzter Ladeversuch ist nicht gescheitert (sonst antwortet der Modus `diarization` mit `503 MODEL_UNAVAILABLE`).
- `diarization.engine` ist immer `local` (seg-3.0 + ReDimNet2 im Prozess); das Feld bleibt fuer Clients, die es lesen. Der fruehere Wert `dia` (externer G3_DIA-Server) kommt nicht mehr vor. `model` ist `g3-whisper/seg3-redimnet2-v4`.
- `speaker_turns` (siehe [`transcript` mit `speaker_turns`](#transcript-mit-speaker_turns-live-sprecher)): `supported: true` nur bei `speaker_turns_enabled`, nutzbarem seg-3.0-Checkpoint und lokal vorhandenem MMS_FA-Checkpoint (`<torch-hub>/checkpoints/model.pt`, fuer die Wortzeiten), sonst `{ "supported": false }`. Die Abfrage prueft nur Dateien, laedt kein Modell und wartet nie auf ein laufendes Laden. `modes`: in welchen Modi das Feld erlaubt ist; fehlt es (aeltere Server), nur in `transcript`.
- `progress` (siehe [`GET /v2/progress/{progress_id}`](#get-v2progressprogress_id)): fehlt bei aelteren Servern; dann gibt es keine Fortschrittsabfrage und ein Client fragt nicht nach.
- `session` (see [`diarization` with `session`](#diarization-with-session-a-recording-that-is-still-running)): `diarization` takes a running recording piece by piece. Missing on older servers, which answer `request.session` with 422. `idle_seconds` is how long a recording waits for its next piece.
- Older servers answer this path with the HTML landing page and status 200, not with 404. A client must treat a non-JSON answer as "not available".

### `GET /v2/progress/{progress_id}`

Purpose (Genesis3 docs/254): wie weit ein laufender `POST /v2/audio/process` ist und wie lange er noch ungefaehr dauert, waehrend der synchrone POST noch offen ist. Gedacht fuer lange `diarization`-Auftraege (ein Abruf alle paar Sekunden).

Ablauf:

1. Der Client waehlt eine eigene ID (16-64 Zeichen `A-Z a-z 0-9 _ -`, z. B. eine UUID ohne Bindestriche) und sendet sie beim POST als Header `X-Progress-ID`. Die `request_id` der Antwort bleibt davon unberuehrt (weiter vom Server vergeben).
2. Waehrend der POST laeuft, fragt er `GET /v2/progress/{progress_id}` mit demselben API-Key ab (Bearer oder `X-API-Key`; ohne konfigurierte Keys offen, die Admin-Session wie bei den anderen v2-Routen).
3. Nach dem Ende bleibt der Eintrag noch `ttl_seconds` (285 s) mit `state` `completed` oder `failed` abrufbar, danach 404.

Eine fehlende, fehlerhafte oder gerade von einem anderen laufenden Auftrag belegte ID ist kein Fehler: der POST laeuft normal, nur ohne Fortschritt (die Abfrage antwortet dann 404). Die Tabelle liegt im Speicher (hoechstens 256 Eintraege, ein Neustart leert sie) und haelt keine Inhalte, nur Zahlen.

Response `200` (`Cache-Control: no-store`):

```json
{
  "schema_version": "2.0",
  "progress_id": "6f1c0f6a2b9e4c47a8d2b1e0c3f4a5b6",
  "state": "running",
  "mode": "diarization",
  "phase": "transcription",
  "phase_index": 8,
  "phase_count": 12,
  "phase_done": 31,
  "phase_total": 74,
  "progress": 0.6421,
  "elapsed_ms": 48210,
  "eta_ms": 27400,
  "audio_duration_ms": 3612000
}
```

Felder:

- `state`: `running`, `waiting` (wartet auf die GPU-Sperre oder in der ASR-Warteschlange, die jemand anderes gerade belegt; eine Diarisierung wartet auch, solange interaktive Anfragen Vorrang haben), `completed`, `failed`.
- `mode`: der Modus des Auftrags, `null` solange der Upload noch laeuft.
- `phase`: Phasen von `diarization` in dieser Reihenfolge: `upload`, `decode`, `vad`, `segmentation`, `speaker_windows`, `clustering`, `embedding`, `language_detection`, `transcription`, `alignment`, `verification`, `finishing`. Uebersprungene Phasen (z. B. ohne Spracherkennung, oder im Turn-Fallback ohne `alignment`/`verification`) zaehlen als erledigt. Die anderen Modi kennen nur `upload`, `decode`, `processing`. `phase_index`/`phase_count` zaehlen in dieser Liste.
- `phase_done`/`phase_total`: erledigte/gesamte Einheiten der Phase (Fenster, Chunks, ASR-Chunks), `null` wenn die Phase keine zaehlbaren Einheiten hat (`upload`, `decode`, `vad`, `clustering`, `finishing`).
- `progress`: 0-1 ueber alle Phasen, jede Phase gewichtet mit ihrer erwarteten Dauer; faellt nie zurueck. `1.0` nur bei `completed`.
- `elapsed_ms`: seit Beginn des POST (bis zum Ende, wenn fertig).
- `eta_ms`: geschaetzte Restzeit. Rest der aktuellen Phase aus ihrer bisherigen Rate (ohne Wartezeit auf die GPU) plus die erwartete Dauer der restlichen Phasen (Millisekunden je Audiosekunde: gemessene Startwerte, laufend ersetzt durch den Mittelwert fertiger Auftraege dieses Prozesses ab 30 s Audio), skaliert damit, wie schnell dieser Auftrag bisher lief. `null`, solange das nicht ehrlich schaetzbar ist: Audio noch nicht dekodiert, `state` `waiting`, oder eine Phase ohne Einheiten laeuft schon laenger als erwartet. `0` nach dem Ende.
- `audio_duration_ms`: Laenge des dekodierten Audios, vorher `null`. Bei einem Stueck mit `session` ist es die ganze Aufnahme bis hierher; `eta_ms` rechnet nur mit dem neuen Teil.

Fehler: `401` mit `error.code` `INVALID_API_KEY` wie die anderen v2-Routen; `404` mit `error.code` `PROGRESS_NOT_FOUND` fuer unbekannte, abgelaufene und fremde IDs (ein anderer Key sieht nie, ob eine ID existiert).

## Public Transcription API

### `POST /transcribe/`

Purpose:

- native local upload/transcription endpoint
- optionally returns a voice embedding

Content type:

- `multipart/form-data`

Form fields:

- `file` (required): audio or video upload
- `engine` (optional): defaults to `local`; only `local` / `lokal` are accepted
- `voice_ident` (optional): boolean, defaults to `false`

Runtime behavior:

- `voice_ident=false` allows the request to use the internal batch queue
- uploads whose sample rate differs from 16 kHz are decoded and resampled by ffmpeg in its own process (a libsamplerate fallback with short chunks is used only when ffmpeg is missing), so a long upload never stalls the server while it is being resampled
- Whisper models split the audio into speech-based chunks before queueing
- the Cohere model receives audio up to 60 s as a single queue item; longer recordings are cut into Silero superchunks so the scheduler can serve other requests between them
- `voice_ident=true` bypasses batching and runs under the local GPU lock
- only this native route can return `voice_vector`
- legacy field names and response shape are unchanged, but `voice_vector` is now always a normalized 192-D ReDimNet2-B6 vector rather than a 512-D legacy vector
- this route never diarizes; multi-speaker audio therefore yields a mixed recording-level vector

Success response without voice embedding:

```json
{
  "transcription": "Hallo Welt",
  "language": "de",
  "total_duration_ms": 842,
  "transcription_duration_ms": 611
}
```

`language` (additive) is the language the ASR model ran with: the detected one for Cohere with the saved language `auto` (see [Language detection on Cohere](#language-detection-on-cohere-auto)), else the effective saved language.

Success response with voice embedding:

```json
{
  "transcription": "Hallo Welt",
  "total_duration_ms": 1568,
  "transcription_duration_ms": 822,
  "voice_vector": [0.0123, -0.0441, 0.2319],
  "voice_vector_duration_ms": 731
}
```

The example vector is shortened for readability; the actual `voice_vector` array has
exactly 192 values. Exact-pattern repetition filtering is enabled by default and can be
disabled for this request with `X-G3-Repetition-Filter: off`.

Typical errors:

- `400`: upload could not be decoded or validated
- `500`: model load or runtime error; the server currently propagates the concrete loader message

### `GET /v1/models`

Purpose:

- lightweight OpenAI-style model listing for compatibility clients

Behavior:

- returns exactly the served models (`loaded_models`), the default model first with `"default": true`; clients store `data[0].id`, so this order is a contract
- `loaded` is whether the model is resident right now (false while it loads or after a failed load); a served model is always listed
- also returns the alias `whisper-1` last (`alias_of` = the default model)
- gated like the transcription routes (open while no client API key exists)
- backend and languages per model are on `GET /v2/capabilities` (`models`)

Example response:

```json
{
  "object": "list",
  "data": [
    {
      "id": "openai/whisper-large-v3-turbo",
      "object": "model",
      "created": 1760000000,
      "owned_by": "genesis",
      "default": true,
      "loaded": true
    },
    {
      "id": "whisper-1",
      "object": "model",
      "created": 1760000000,
      "owned_by": "genesis",
      "default": false,
      "loaded": true,
      "alias_of": "openai/whisper-large-v3-turbo"
    }
  ]
}
```

### `GET /v1/load`

Load of this service (shared G3 load meter `backend/g3_load.py`, schema 1, identical in G3_EMBED, G3_RERANK,
G3_WHISPER and G3_OmniVoice). Same gate as `GET /v1/models`, `Cache-Control: no-store`, answered from memory (no NVML
call in the request). `?history=1` adds `history`.

```json
{
  "object": "load", "schema": 1, "service": "whisper", "server_time": 1797540000.123, "sample_interval_s": 1.0,
  "windows_s": [1, 5, 10, 30, 60],
  "busy": {"1": 0.0, "5": 0.0, "10": 0.0, "30": 0.0, "60": 0.0},
  "requests_per_s": {"1": 0.0, "5": 0.0, "10": 0.0, "30": 0.0, "60": 0.0},
  "inflight": 0, "queued": 0,
  "clients": {
    "self": {"busy": {"1": 0.0, "...": 0.0}, "requests_per_s": {"1": 0.0, "...": 0.0}, "inflight": 0},
    "others": {"busy": {"1": 0.0, "...": 0.0}, "requests_per_s": {"1": 0.0, "...": 0.0}, "inflight": 0}
  },
  "gpus": [{"index": 0, "uuid": "GPU-...", "name": "NVIDIA GeForce RTX 3090",
            "util": {"1": 0.0, "...": 0.0}, "mem_used_mb": 0, "mem_total_mb": 24576, "power_w": 0.0}],
  "history": {"bucket_s": 10, "points": [{"t": 1797539100, "busy": 0.0, "others_busy": 0.0, "gpu_util_max": 0.0, "requests": 0}]}
}
```

- Measured work: `POST /transcribe/`, `POST /v1/audio/transcriptions`, `POST /v2/audio/process` (every mode, live and
  background class alike: a long transcript or a diarization is one request until its result) and the admin
  benchmark and history retry. Not measured: `/v1/load`, `/v1/models`, `/v2/capabilities`, `/v2/progress/...`,
  `/health`, the other admin routes and static files.
- `busy[w]`: share of the last w completed seconds in which at least one measured request was in progress (wall
  clock, 0..1). `requests_per_s[w]`: measured requests started per second.
- `clients.self` / `clients.others`: processing time of the requests of this caller / of everyone else in the window
  divided by its length (capped at 1.0). The caller is identified by the `X-G3-Client` header (up to 64 characters
  `[A-Za-z0-9._:-]`), else a SHA-256 of its API key, else its IP.
- `queued`: long jobs the batch worker has not admitted yet plus every GPU phase (ASR batch, diarization, language
  detection; of live requests, running recordings and files) waiting for the local GPU lock.
- `gpus`: the cards this service uses, NVML utilisation of the whole card (all processes) sampled once per second;
  empty without NVML.
- `history`: 15 minutes in 90 buckets of 10 s, oldest first, empty buckets as zeros; `others_busy` excludes the caller.

### `GET /health`

Whether the server answers, and the state of its models. Needs no API key and names no paths, devices or error texts:

```json
{"ok": true, "service": "G3_WHISPER", "default_model": "CohereLabs/cohere-transcribe-2.0",
 "served_models": ["CohereLabs/cohere-transcribe-2.0", "openai/whisper-large-v3-turbo"],
 "loaded_models": ["CohereLabs/cohere-transcribe-2.0"],
 "model_states": {"CohereLabs/cohere-transcribe-2.0": "resident", "openai/whisper-large-v3-turbo": "failed"}}
```

- Always `200` while the server answers, also when a model is not loaded. To know whether requests will work, look at
  `model_states[default_model]`: `resident` (in memory), `loading`, `failed` (the last load failed), `not_loaded`.
- `served_models`: the configured models, default first. `loaded_models`: those in memory right now.
- During the start (warmup) no port is open yet, so there is no answer at all.
- Servers before this version answer `200` with the HTML landing page: check the content type before reading JSON.
- HTTPS is not part of it, see `GET /v1/tls`.

### `GET /v1/tls`

HTTPS access of this service (shared G3 module, schema 1). Needs no API key, holds public data only,
`Cache-Control: no-store`. On both ports the same answer:

```json
{"schema": 1, "enabled": true, "port": 17861, "cert_sha256": "<64 lower-case hex digits>",
 "ca_sha256": "<64 lower-case hex digits>", "not_after": "2031-12-28T00:00:00Z",
 "names": ["192.0.2.10", "whisper.example", "localhost", "127.0.0.1", "::1"], "ca_pem": "-----BEGIN CERTIFICATE-----\n...",
 "created": "2026-12-28T00:00:00Z"}
```

- `port`: HTTPS port on the same host, with the same routes and API keys. An admin can change it while the service runs. `cert_sha256`: SHA-256 of the server
  certificate (DER). `ca_pem`: the CA to trust for this service only, exactly one certificate of at most 16 KiB.
  `ca_sha256`: SHA-256 of that CA (DER); this is what a client remembers per address. Compute it from `ca_pem` yourself.
  `names`: IPs and host names in the certificate, without prefix. `not_after`: ISO 8601 in UTC.
- `created` (ISO 8601 in UTC, information only): when this service made the certificate and its CA. Missing with an own
  certificate (`G3_TLS_CERT_FILE`).
- Switched off: `{"schema": 1, "enabled": false}`. Switched on but not usable: the same plus `error`, one of
  `config_error`, `certificate_error`, `certificate_expired`, `cryptography_missing`, `port_unavailable`, `not_ready`
  (still being prepared, ask again), `listener_stopped`, `no_lifespan`, `internal_error`; the reason is in the server log.
- After `port_unavailable`, `listener_stopped`, `certificate_error` and `internal_error` the server tries again about
  every 30 s. The error stays until HTTPS is back, then the answer is `enabled: true` as before. No new certificate or CA is created on the way.
- `certificate_expired`: `not_after` has passed by the server's clock. The HTTPS port still answers, but clients that
  check the certificate refuse it. The certificate is not renewed on its own.
- For monitoring: ask this route over HTTP and alert when `enabled` is not `true`. `/health` says nothing about HTTPS.
- `curl` on Windows needs `--ssl-no-revoke` next to `--cacert`, because the CA has no revocation list.
- Servers before this version answer 404: treat it like switched off.
- No silent fallback: a client that has used HTTPS with this address once must not send keys or content over HTTP by
  itself when the answer says `enabled: false`, carries `error`, is 404 or missing. The answer over HTTP can be forged,
  and a fault would otherwise go unnoticed. Report it and let the user decide. The same goes for another `ca_sha256`.
- Ask only a service you address directly. Behind a gateway the port is not the gateway's.

### `POST /v1/audio/transcriptions`

Purpose:

- OpenAI-compatible transcription route for clients that expect the Whisper API shape

Content type:

- `multipart/form-data`

Accepted form fields:

- `file` (required)
- `model` (optional, default `whisper-1`)
- `language` (optional)
- `prompt` (optional)
- `response_format` (optional, default `json`)
- `temperature` (optional, default `0.0`)

Compatibility notes:

- internally this route calls the native transcription path with `engine=local` and `voice_ident=false`
- `model` picks one of the served models: empty or `whisper-1` = the default model; a served model's id (any case), its short name after the `/` or its catalog label = that model, run with that model's own settings
- any other `model` is `404` and loads nothing:
  `{"error": {"code": "model_not_loaded", "message": "model 'X' is not loaded on this server", "type": "invalid_request_error", "param": "model", "loaded_models": [...]}}`.
  With the admin setting `unknown_model_fallback` a name that is no catalog model at all (a client's own default name) runs on the default model instead; a catalog model that is not served is always `404`
- `response_format` affects the response body
- `language`, `prompt`, and `temperature` are accepted for compatibility but are not applied independently from the saved server settings
- with Cohere and the saved language `auto`, the language is detected per request like on `/v2/audio/process`; `verbose_json` reports the language that was applied
- exact-pattern repetition filtering is enabled by default; `X-G3-Repetition-Filter: off` disables it without changing the selected response shape

Response shapes:

- `response_format=json`

```json
{
  "text": "Hallo Welt"
}
```

- `response_format=text`

```text
Hallo Welt
```

- `response_format=verbose_json`

```json
{
  "task": "transcribe",
  "language": "de",
  "duration": 0.611,
  "text": "Hallo Welt",
  "segments": []
}
```

## Admin API

### `POST /api/admin/auth/login`

Purpose:

- verifies an admin username/password
- sets the `g3_whisper_session` httpOnly cookie
- reports whether a password change is required

Request:

```json
{
  "username": "admin",
  "password": "admin"
}
```

Response:

```json
{
  "username": "admin",
  "must_change_password": true
}
```

### `POST /api/admin/auth/change-password`

Purpose:

- changes the password for the logged-in admin user
- issues a fresh session cookie after the password change

Request:

```json
{
  "current_password": "admin",
  "new_password": "new-password"
}
```

Response:

```json
{
  "ok": true,
  "must_change_password": false
}
```

### `GET /api/admin/auth/whoami`

Purpose:

- validates the current session cookie
- returns the active admin user and password-change state

### `POST /api/admin/auth/logout`

Purpose:

- deletes the current admin session and clears the session cookie

### `GET /api/admin/api-keys`

Purpose:

- lists client API key metadata; `usage.last_used_at` is the day of the last use (`2026-12-28`, time zone of the server)
  or `null`, never the time
- plaintext tokens are never returned after creation

### `POST /api/admin/api-keys`

Purpose:

- creates a client API key for public transcription callers
- returns the plaintext token exactly once

### `DELETE /api/admin/api-keys/{key_id}`

Purpose:

- deletes a client API key

All operational endpoints below require a completed admin login session.

### `GET /api/admin/settings`

Purpose:

- returns current saved settings
- returns UI options for models, devices, precisions, and languages
- returns the currently loaded model identifier if a model is already in memory
- `model_fields` lists the fields of each backend, `service_fields` the service-wide ones; these two lists drive the admin form
- `settings.model_profiles` holds the tuned values per model id (see `POST /api/admin/models/select`), read-only here
- `settings.loaded_models` holds the served models with their overrides (see `PUT /api/admin/models/served`), read-only here: `PUT /api/admin/settings` ignores the key. `model_override_fields` lists the override keys, `loaded_model_identifiers` the identifier of every resident served model, `options.models[].served` marks the served models
- `settings.unknown_model_fallback` (service-wide, default `false`): see `POST /v1/audio/transcriptions`
- `options.devices[].bf16` (cuda devices only, when CUDA is available): whether that card runs bf16 (compute capability 8.0+)
- `PUT`: a changed value of a key the default model's `loaded_models` entry overrides replaces that override (the form edits the default model); the save holds the model-selection lock, so a parallel selection or served-models apply is `409`

Response shape:

```json
{
  "settings": {
    "local_model": "openai/whisper-large-v3-turbo",
    "local_gpu_device": "auto",
    "local_model_precision": "fp16",
    "local_model_cache_path": ".\\models",
    "transcription_language": "auto",
    "batch_max_segments": 16,
    "batch_max_audio_seconds": 100.0,
    "cuda_memory_trim_after_batch": true,
    "cohere_cuda_graphs": true,
    "cohere_language_detection": true,
    "redimnet_max_batch_size": 8,
    "debug_retain_history_audio": false,
    "huggingface_token": "hf_xxx",
    "segmentation_model_path": "",
    "speaker_turns_enabled": true,
    "model_profiles": {
      "openai/whisper-large-v3-turbo": { "batch_max_segments": 16, "transcription_language": "de" }
    }
  },
  "options": {
    "models": [
      {
        "label": "Whisper Large v3 Turbo",
        "value": "openai/whisper-large-v3-turbo",
        "backend": "whisper",
        "active": true,
        "loaded": true
      }
    ],
    "devices": [
      { "label": "Auto (Empfohlen)", "value": "auto" },
      { "label": "GPU 0 (NVIDIA GeForce RTX 3090, 24 GB)", "value": "cuda:0" }
    ],
    "precisions": [
      { "label": "INT8 (bitsandbytes)", "value": "int8_bnb" },
      { "label": "FP16", "value": "fp16" }
    ],
    "languages": [
      { "label": "German (de)", "value": "de" }
    ]
  },
  "models": [
    {
      "id": "CohereLabs/cohere-transcribe-2.0",
      "label": "Cohere Transcribe 2.0 (2B)",
      "backend": "cohere_transcribe_v2",
      "status": "partial",
      "local_path": null,
      "cache_path": "X:\\dev\\G3_WHISPER\\models\\models--CohereLabs--cohere-transcribe-2.0",
      "storage_root": "X:\\dev\\G3_WHISPER\\models",
      "approx_size_gb": 4.3,
      "size_on_disk_gb": 0.0,
      "error": null,
      "updated_at": null,
      "active": false,
      "loaded": false
    }
  ],
  "loaded_model_identifier": [
    "openai/whisper-large-v3-turbo",
    "auto",
    ".\\models",
    "fp16"
  ],
  "model_fields": {
    "whisper": ["local_gpu_device", "local_model_precision", "transcription_language"],
    "cohere_transcribe_v2": ["local_gpu_device", "local_model_precision", "transcription_language", "cohere_cuda_graphs", "cohere_language_detection"],
    "parakeet": ["local_gpu_device"]
  },
  "service_fields": [
    "local_model_cache_path",
    "huggingface_token",
    "segmentation_model_path",
    "speaker_turns_enabled",
    "debug_retain_history_audio"
  ]
}
```

`model_fields` is shortened here; the full lists are `MODEL_SETTINGS_FIELDS` in `backend/genesis_whisper_server_storage.py`.

### `PUT /api/admin/settings`

Purpose:

- validates and persists admin settings
- reloads the model if model-related settings changed, including precision

Request body:

```json
{
  "local_model": "openai/whisper-large-v3-turbo",
  "local_gpu_device": "auto",
  "local_model_precision": "fp16",
  "local_model_cache_path": ".\\models",
  "transcription_language": "auto",
  "batch_max_segments": 16,
  "batch_max_audio_seconds": 100.0,
  "cuda_memory_trim_after_batch": true,
  "cohere_cuda_graphs": true,
  "cohere_language_detection": true,
  "redimnet_max_batch_size": 8,
  "debug_retain_history_audio": false,
  "huggingface_token": "hf_xxx"
}
```

Response fields:

- `ok`
- `settings`
- `model_reloaded`
- `model_loaded`
- `load_error`: the real load error when `model_loaded` is `false`, otherwise `null`
- `options`
- `models`
- `loaded_model_identifier`
- `model_fields`
- `service_fields`

Notes:

- every successful PUT also stores the tuned values under the current `local_model` in `model_profiles`. The values themselves stay top-level keys, provisioning scripts keep editing those directly.
- `local_model` stays accepted here: it changes the model with the sent values, applies no profile or tier, and a failed load keeps the saved selection (`ok: true`, `model_loaded: false`, `load_error` set). The admin UI uses `POST /api/admin/models/select` instead.
- `409` while a model selection is running
- optional `expected_local_model` names the model the sent values were loaded for. It is not stored. When another model is active by now the PUT saves nothing and answers `409` with `detail: "active_model_changed"`, so a form opened before a switch cannot put the old model's values, its language included, onto the new model. The admin UI sends it and reloads the form. Callers that omit it are not checked.
- `huggingface_token` can be stored via this route and is then reused by later manual cache downloads and runtime model loads.
- `batch_max_segments` defaults to `16` and `batch_max_audio_seconds` to `100`; together they cap one worker batch. The audio cap bounds both the VRAM a Cohere batch needs and the time a live request waits for the running bulk batch (about 1 s at 100 s of audio on an RTX 4090/5090).
- `scheduler_long_job_min_chunks` (default `5`) marks a request with at least that many chunks as a long job; `scheduler_max_parallel_long_jobs` (default `2`, `0` = unlimited) caps how many long jobs are scheduled at once, further ones wait FIFO. Short requests never wait for a slot, and an interactive long job (see the next point) only counts the interactive long jobs.
- GPU priority: every local GPU phase (ASR batches, language detection, embeddings, seg-3.0, ReDimNet, MMS_FA, verification) waits for one GPU lock with three classes. Interactive: `embedding`, `transcript` and `transcript_embedding` up to 60 s of audio (with their language detection and `speaker_turns`), `/v1/audio/transcriptions`, `/transcribe/` and the admin routes. Live: a running recording (`request.session`) that keeps pace with the clock, in slices a quarter of the usual size. Background: every other phase of `diarization` and a `transcript`/`transcript_embedding` longer than 60 s, including its ASR batches. A waiter gets the lock only while none of a higher class waits, FIFO inside each class. A running hold is never interrupted, so a live request waits at most for the bulk slice or ASR batch that is running (an ASR batch up to `batch_max_audio_seconds`: about 1 s at the default 100 s, about 2.3 s at 400 s on an RTX 3090), never for the queue behind it. Background work has no ageing: it waits as long as interactive work keeps arriving. While jobs of a higher class have chunks, ASR batches are built from them only; a batch is put together once the worker owns the GPU lock, so a request that arrives while the worker waits still rides in that batch.
- `scheduler_first_chunk_fast_path` (default `true`) gives a request that has not been served yet a small batch of its own instead of a seat in a full batch of a long recording; batches are always shared round-robin between active requests.
- `cuda_memory_trim_after_batch` defaults to `true`: once every local GPU phase (ASR batches, ReDimNet clouds, MMS_FA alignment, verification, embeddings, startup warmups, model reloads) has been quiet for 5 s, Whisper releases the unused process-wide CUDA allocator pool so the idle footprint stays near the model floor on a shared GPU; the next request re-reserves its pool (about +80 ms once for a ReDimNet batch). Disable it only on a dedicated GPU.
- `cohere_cuda_graphs` defaults to `true`: Cohere 2.0 on CUDA is decoded by the server's own greedy decoder: one decoder step recorded as a CUDA graph and replayed per token, plus encoder graphs for batches of up to 2 rows (no `torch.compile`). Batches are padded to 1/2/4/8/16 rows and 10/20/26/35 s; all shapes are recorded when the model loads and pin about 0.74 GB (RTX 5090, bf16). More than 16 rows and any failure decode with `model.generate`; about 1 in 10 texts differs from eager decoding in single words. Changing it does not reload the model (`model_reloaded` stays `false`); it applies on the next model load (server restart or a change of model, device, precision or cache path). `int8_bnb`, CPU loads, Whisper and Parakeet ignore it.
- `cohere_language_detection` (strict boolean, default `true`) turns on language detection for Cohere with an effective language `auto` (see [Language detection on Cohere](#language-detection-on-cohere-auto)); off, Cohere 2.0 decodes `auto` with its own detection, results report `auto`, nothing is labelled and long files are not cut at language changes. `de` is only the label fallback when detection is on but unavailable or the audio is too short. The loaded Cohere 2.0 model is the detector, so there is no detection model to choose, download or load. Changing the key never reloads the ASR model (`model_reloaded` stays `false`). It is not a preset key, so loading a preset never turns detection off.
- `redimnet_max_batch_size` (default `8`, allowed `1`/`2`/`4`/`8`; other numbers snap down to the next allowed value, a non-number falls back to `8`) is the largest ReDimNet CUDA batch for speaker clouds, verification and embeddings. The reserved pool scales with it (RTX 5090: 746 / 1442 / 2816 MiB for 2 / 4 / 8; 60-min diarization 23.2 s at 4 vs 19.6 s at 8). It applies on save without a restart: a loaded ReDimNet is re-warmed for the new buckets and its old pool released (`model_reloaded` stays `false`).
- ReDimNet and MMS_FA alignment run on the `local_gpu_device` card like the ASR model; changing the device moves them on save.
- `debug_retain_history_audio` defaults to `false` and works only while debug recording is on (`GET /api/admin/debug`). Then successful public API requests may retain their byte-identical original upload for the 25-row admin history; disabling it or debug recording blocks access immediately and purges retained audio after active readers finish.
- updates are partial merges; omitted fields keep their saved value, so older admin clients cannot remove newer settings
- `local_gpu_device` `cuda:N` follows nvidia-smi numbering: the server sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` (unless the environment sets it) before torch initialises CUDA; device options show index, name and memory size
- a fresh install (no settings file) starts with the defaults (`local_model` `CohereLabs/cohere-transcribe-2.0`) plus the `24GB VRAM` preset and saves them; existing settings files are left alone
- the removed model `CohereLabs/cohere-transcribe-03-2026` is migrated to `CohereLabs/cohere-transcribe-2.0` wherever it is still named: a saved `local_model`, a saved preset and a `model_profiles` entry (unless 2.0 already has its own profile) on load, with one log line and the saved `local_model_precision` kept, and a `local_model` / `model_id` in a settings, select or download request. `POST /api/admin/models/delete` does not migrate the id, so it can never delete 2.0 by its predecessor's name. The model files of 03-2026 stay on disk
- `language_detection_model` (the removed Whisper language detector) is gone, also from `options` and `model_fields`: a `PUT` that still sends it is accepted and does not store it, and a settings file that still contains it loads without error and loses it on the next save
- `batch_wait_time_ms` (the removed batch wait) is gone, also from `model_fields` and the preset keys: a `PUT` that still sends it (older admin clients, the Genesis3 client) is accepted and does not store it, and a settings file, `model_profiles` entry or saved preset that still contains it loads without error and loses it on the next save. The server never holds a batch back: the batch worker plans a batch again once it got the GPU, so requests that arrived while the GPU was busy share it
- the settings of the removed G3_DIA integration (`diarization_engine`, `dia_server_base_url`, `dia_api_key`, also their `*_effective`/`*_source`/`*_configured` response fields) are gone: a `PUT` that still sends them is accepted and ignores them, and a settings file that still contains them loads without error and loses them on the next save; `DIA_SERVER_BASE_URL`/`DIA_SERVER_API_KEY` are no longer read
- Diarisierung (V5-fast): der Modus `diarization` rechnet die Sprechertrennung immer im Prozess (seg-3.0-Sprecherzahl, ReDimNet2-Fenster 3 s/0,5 s, 1,5 s/0,25 s und 0,75 s/0,25 s mit Silero-Filter, AHC, Viterbi-Nachsegmentierung, Pruefung der lokalen Sprecher, Abstands- und Teilungspruefung der Cluster, Overlap-Fuellung mit der weichen seg-3.0-Overlap-Wahrscheinlichkeit) und liefert danach Speaker-Clouds, Verfeinerung, WXC und den Abgleich bekannter Sprecher. Ohne ladbaren seg-3.0-Checkpoint antwortet er mit `503 MODEL_UNAVAILABLE`. Stand "V5-fast": Silero laeuft neben seg-3.0; die 3-s- und 1,5-s-Fenster rechnet eine reine FP16-Kopie von ReDimNet (nur fuer die Diarisierung, rund 25 MB; die oeffentlichen Stimmvektoren bleiben beim bisherigen Modell) in doppelt so grossen Batches wie `redimnet_max_batch_size`; 0,75-s-Fenster werden erst nach dem Clustern gerechnet und nur dort, wo die Zuordnung unsicher ist (Abstand der besten zwei Cluster unter 0,3, seg-3.0-Overlap oder Sprecherwechsel; auf den vier Messdateien 2 bis 23 % der 0,75-s-Fenster); dazu je lokalem seg-3.0-Sprecher ein Mittelwert der ohnehin gerechneten Fenster als Zusatzterm, ohne eigenen GPU-Lauf. Gemessen (Forschungsbench gegen menschliche Referenz-RTTMs, Overlap mitgezaehlt, DER ohne Collar, Dateimittel): auf den 129 Abstimmungsdateien (synthetisch, AMI, VoxConverse dev) 10,17 % (V5 10,23 %, frueherer G3_DIA 12,25 %), Sprecherzahl 100 richtig (V5 100, der fruehere G3_DIA 95); auf 81 gehaltenen, einmal bewerteten Dateien (AMI, AMI-SDM, VoxConverse-Test) 12,37 % (V5 12,39 %, zeitgewichtet 0,10 Punkte besser als V5), VoxConverse-Test 11,17 % (V5 11,13 %, gleichauf; frueherer G3_DIA 12,77 %), Sprecherzahl 46 richtig (V5 46, frueherer G3_DIA 40). Diarisierung ohne ASR auf einer RTX 3090 etwa 1,16 s je Audiominute (V5 1,88 s), reservierter CUDA-Pool unveraendert rund 1,9 GiB. Der bisherige V5-Ablauf bleibt intern abrufbar (`run_local_diarization(..., params=V5_PARAMS, half_embed=False)`).
- `segmentation_model_path` (leer = HF-Cache, siehe Laufzeithinweise) und `speaker_turns_enabled` (strikter Boolean, Standard `true`; wirkt nur mit nutzbarem Checkpoint) gehoeren zu den Dienstfeldern, nicht zu Presets. Speichern laedt kein ASR-Modell neu; ein geladenes seg-3.0 mit anderem Pfad oder Geraet wird freigegeben und beim naechsten Gebrauch neu geladen.

### `GET /api/admin/settings/presets`

Purpose:

- lists the named settings presets: the built-in GPU tiers first, in tier order, then the saved presets by name
- built-in tiers (identical names across the G3 services): `32GB VRAM` (RTX 5090, every G3 service on one card), `24GB VRAM` (RTX 4090 or RTX 3090, every G3 service on one card) and `24+8 VRAM` (3090 + 2070S box, Whisper on the 24 GB card). Whisper has no `8+24 VRAM` tier (it does not fit the 8 GB card); the diarization runs inside Whisper, so this service leaves the 8 GB card unused.
- a tier with a `target_vram_gb` gets `local_gpu_device` set to the CUDA card whose total memory matches within 2 GiB (machines number their cards differently); if no card matches, `local_gpu_device` is left out and `note` explains why. Single-card tiers never set the GPU.
- `model_id` is derived for each item and never part of `values`: `32GB VRAM`, `24GB VRAM` and `24+8 VRAM` belong to Cohere 2.0, `Parakeet 8GB VRAM` to Parakeet, a saved preset to its `values.local_model`. `null` means usable for every model.

Query params:

- `model_id` (optional): only the presets of that model plus the ones with `model_id: null`

Response shape:

```json
{
  "presets": [
    {
      "name": "24+8 VRAM",
      "built_in": true,
      "description": "3090 + 2070S box, Whisper on the 3090 (24 GB) ...",
      "target_vram_gb": 24,
      "note": null,
      "model_id": "CohereLabs/cohere-transcribe-2.0",
      "values": {
        "local_model_precision": "bf16",
        "cohere_cuda_graphs": true,
        "batch_max_segments": 16,
        "batch_max_audio_seconds": 400.0,
        "cuda_memory_trim_after_batch": true,
        "redimnet_max_batch_size": 4,
        "local_gpu_device": "cuda:0"
      }
    },
    {
      "name": "lab",
      "built_in": false,
      "description": "",
      "target_vram_gb": null,
      "created_at": "2026-10-16T12:00:00",
      "note": null,
      "model_id": null,
      "values": { "batch_max_segments": 8 }
    }
  ]
}
```

### `PUT /api/admin/settings/presets/{name}`

Purpose:

- saves (or replaces) a user preset from settings values; `created_at` is kept on replace

Request body:

```json
{ "values": { "batch_max_segments": 8, "local_gpu_device": "cuda:1" } }
```

Notes:

- only the preset keys are stored: `local_model`, `local_gpu_device`, `local_model_precision`, `batch_max_segments`, `batch_max_audio_seconds`, `scheduler_long_job_min_chunks`, `scheduler_max_parallel_long_jobs`, `scheduler_first_chunk_fast_path`, `cuda_memory_trim_after_batch`, `cohere_cuda_graphs`, `redimnet_max_batch_size`. Every other key (token, model cache path, language, debug audio) is dropped; the kept values are normalised exactly like saved settings.
- names are trimmed, inner whitespace collapsed, at most 64 characters
- `400` for an empty or too long name, a built-in tier name, or values without any preset key
- presets are stored in `logs/genesis_whisper_presets.json` next to the settings file (atomic write)
- loading a preset in the admin UI only fills the settings form; `PUT /api/admin/settings` applies it with the usual validation and model reload rules

### `DELETE /api/admin/settings/presets/{name}`

Purpose:

- deletes a saved preset
- `400` for a built-in tier name, `404` if no saved preset has that name

### `GET /api/admin/models`

Purpose:

- returns the cache-manager status list for the selected storage path

Query params:

- `storage_path` (optional): overrides the configured model storage root for the status query

Response shape:

```json
{
  "models": [
    {
      "id": "CohereLabs/cohere-transcribe-2.0",
      "label": "Cohere Transcribe 2.0 (2B)",
      "backend": "cohere_transcribe_v2",
      "status": "partial",
      "local_path": null,
      "cache_path": "X:\\dev\\G3_WHISPER\\models\\models--CohereLabs--cohere-transcribe-2.0",
      "storage_root": "X:\\dev\\G3_WHISPER\\models",
      "approx_size_gb": 4.3,
      "size_on_disk_gb": 0.0,
      "error": null,
      "updated_at": null,
      "active": false,
      "loaded": false
    }
  ]
}
```

`active` marks the default model, `served` the models in `loaded_models`, `loaded` the models resident in memory.
Served models also carry `serving_state` (`resident`, `loading` while a load of that model runs, `failed`,
`not_loaded`), `load_error` (the last load error), `device` and `weights_mb` (of a resident torch model, else `null`).
A resident torch model also reports `precision`, the dtype its weights really have (`float16`, `bfloat16`,
`float32`; e.g. `float16` for a `bf16` setting on a card without bf16), and `requested_precision`, the precision
setting it was loaded with (`bf16`, `fp16`, `fp32`, `int8_bnb`, `fp8`); both are `null` otherwise (Parakeet runs in
ONNX and has neither). The list is always the full catalog, so the admin can download and choose.

Status values currently used:

- `missing`
- `partial`
- `downloading`
- `ready`
- `error`

Notes:

- A Cohere 2.0 snapshot is only considered `ready` if `config.json`, `processor_config.json`, `tokenizer_config.json`, `tokenizer.json` and the weights (`model.safetensors` or its index) are all present locally.
- A snapshot of the removed `CohereLabs/cohere-transcribe-03-2026` that is still in the cache is not listed and never deleted by the server.

### `POST /api/admin/models/select`

Purpose:

- selects the active ASR model (`local_model`) and loads it; what the admin UI's "Load model" button calls

Request body:

```json
{ "model_id": "openai/whisper-large-v3-turbo" }
```

Behavior:

- the tuned values of the old model go to its profile in `model_profiles`, the target's profile applies. Tuned are the preset keys without `local_model` and `local_gpu_device`, plus `transcription_language`.
- a target without a profile starts from the tier it owns (Cohere `24GB VRAM`, Parakeet `Parakeet 8GB VRAM`), a Whisper size keeps the current values, except that it does not take over Cohere 2.0's precision (selected from 2.0 it starts with `fp16`; bf16 is measured for 2.0 only)
- the language must not change for clients: a target without a profile takes the old model's language. `auto` is handed on as `auto`, with Cohere's language detection on or off (Whisper then detects by itself)
- device, cache path, token, diarization settings and the debug audio switch do not move
- the settings are saved first, then the model loads under the GPU lock and ReDimNet and MMS_FA are re-prepared when needed, the same path as `PUT /api/admin/settings`
- the same model while it is loaded is a no-op with `ok: true` and `model_reloaded: false`
- the same model while it is not loaded loads it: this is the retry after a failed load. No setting changes and `model_reloaded` is `true`; a load that fails again is a `500` and the selection stays.
- requests that were accepted during a selection that failed run on the restored model instead of repeating the failing load. A request that named its own language keeps it, unless it equals the failed model's language. `models.asr.id` and the history name the restored model. Only one case cannot move: a chunk longer than 30 s made for Cohere or Parakeet when Whisper is restored, because Whisper would cut it. That request gets a retryable `503` (`/v2/audio/process`: `MODEL_UNAVAILABLE`).
- a selected model that is not served yet takes the old default's place in `loaded_models`; a served model only becomes the default (both stay resident). Other served models are not touched.
- after a successful switch the old default is no longer served: it is unloaded and requests already queued under it move to the new default model (like after a failed selection), so nothing reloads a model that is not served.

Status codes:

- `200`: the shape of `PUT /api/admin/settings` with `model_loaded: true`
- `400`: unknown model id
- `409`: the model is not downloaded (`status` is not `ready`), so a selection never blocks the GPU lock on a download; or another selection is running
- `500`: the load failed. On a switch selection and values are restored, the old model is reloaded and `detail` carries the real error text. On a retry of the active model only `detail` differs.

### `PUT /api/admin/models/served`

Purpose:

- sets which models this server serves (`loaded_models`) and the default among them, and applies it

Request body:

```json
{
  "loaded_models": [
    { "id": "CohereLabs/cohere-transcribe-2.0" },
    { "id": "openai/whisper-large-v3-turbo", "local_gpu_device": "cuda:1", "local_model_precision": "fp16" }
  ],
  "default_model": "CohereLabs/cohere-transcribe-2.0"
}
```

Behavior:

- entry keys: `id` plus the per-model overrides `local_gpu_device`, `local_model_precision`, `batch_max_segments`, `cohere_cuda_graphs`, `transcription_language` (missing = the value the model runs with without one)
- `default_model` must be one of the entries; without it the current default stays if it is still served, else the first entry. A new default is a model selection: its tuned values move to the top level, the old default's go to its profile
- unloads removed models (their queued jobs move to the default model), loads added ones, reloads entries whose load values (device, precision, cache path, own CUDA-graph switch) changed and retries served models that are not resident. Only those models: the others keep serving
- a model that fails to load stays served and is reported in `load_errors` and as `serving_state: "failed"`
- `batch_max_segments` of an entry caps that model's forward pass; `local_model_precision` `bf16` on a card below compute capability 8.0 (RTX 2070 SUPER) loads in `fp16` with a log line (`options.devices[].bf16` of `GET /api/admin/settings` says which card can)
- request paths never download a model; a failed request-path load is retried after 60 s at the earliest (admin loads always try)

Status codes:

- `200`: the shape of `PUT /api/admin/settings` plus `load_errors` (`{model id: error}`)
- `400`: empty list, unknown model id, a model listed twice, unknown per-model keys, or a `default_model` that is not in the list
- `409`: an added model is not downloaded, or a model selection or a settings save is running

### `POST /api/admin/models/download`

Purpose:

- starts or resumes a background model download for the selected cache path

Request body:

```json
{
  "model_id": "CohereLabs/cohere-transcribe-2.0",
  "storage_path": ".\\models",
  "huggingface_token": "hf_xxx"
}
```

Response fields:

- `job`
- `models`

Notes:

- `huggingface_token` is optional and not needed for the built-in ASR models (none is gated). If it is omitted, the server falls back to the saved admin settings token and then to `HUGGINGFACE_TOKEN` / `HF_TOKEN`.

### `POST /api/admin/models/delete`

Purpose:

- removes the cached repository directory for a managed model from the selected storage path

Request body:

```json
{
  "model_id": "openai/whisper-small",
  "storage_path": ".\\models"
}
```

Response fields:

- `ok`
- `removed`
- `removed_path`
- `storage_root`
- `models`

Status codes:

- `400`: unsupported model id, or the model is still downloading
- `409`: the model is the active one, select another model first; or it is served (`loaded_models`), untick it first; or a model selection is running

### `GET /api/admin/stats`

Purpose:

- returns aggregate summary metrics (counted since the server start) and the recent transcription history

Response fields:

- `summary.total_requests`
- `summary.avg_total_duration_ms`
- `summary.avg_transcription_duration_ms`
- `summary.failed_batches`
- `history` with up to 25 entries of the last 5 minutes; while debug recording is on, the last 25 without a time limit

History entry fields currently include:

- `timestamp`
- `source_ip`
- `engine`
- `model_id`
- `transcription_language`
- `total_duration_ms`
- `transcription_duration_ms`
- `voice_vector_duration_ms`
- `history_id`
- `retry_of`
- `retry_mode` (`transcript`, `transcript_embedding`, or `null`)
- `debug_audio`
- `transcript_chars` (length of the transcript)
- `transcript` (only on entries made while debug recording is on; removed when it ends)
- `voice_ident_requested`
- `batched`
- `segment_count`
- `batch_ids`

`transcription_duration_ms` and `voice_vector_duration_ms` are separate wall-clock phase
measurements. They include queue and GPU-lock waiting, which makes the history useful for
diagnosing occasional latency spikes. `debug_audio` is a sanitized object such as:

```json
{
  "status": "available",
  "filename": "recording.m4a",
  "content_type": "audio/mp4",
  "size_bytes": 203728759,
  "capture_duration_ms": 91
}
```

Non-retained rows use `status: "not_retained"` and may report `disabled`,
`not_captured`, `capture_in_progress`, `file_too_large`, `storage_quota`, or
`capture_failed` as the reason.
This response never contains audio bytes, Base64 data, temporary filenames, or internal
filesystem paths.

### `GET /api/admin/history/{history_id}/audio`

Purpose:

- downloads the byte-identical original upload retained for a visible history row
- requires a completed admin session

The response uses the original media type and a sanitized download filename. It includes
`Cache-Control: private, no-store` and `X-Content-Type-Options: nosniff`. Missing, evicted,
disabled, or otherwise unavailable audio returns HTTP 404. Each original is limited to
256 MiB, the complete debug store is limited to 2 GiB, and retained files are purged when
they leave the 25 visible rows. Disabling debug capture or debug recording immediately blocks new downloads;
an already active download completes before its underlying file is removed.

### `POST /api/admin/history/{history_id}/retry`

Purpose:

- retranscribes retained audio on the server without a browser download and re-upload
- uses current model/server settings and creates a new history entry with its own timings

Supported retry modes are `transcript` and `transcript_embedding`. Legacy
`voice_ident=true` maps to `transcript_embedding`; legacy/v1 requests without voice
identification map to `transcript`; v2 transcript modes remain unchanged. Pure `embedding`
and `diarization` entries expose `retry_mode: null` because speaker profiles and request metadata
are not retained.

A successful response identifies the new entry and its source:

```json
{
  "ok": true,
  "history_id": "new-history-id",
  "retry_of": "source-history-id",
  "mode": "transcript_embedding",
  "status": "completed"
}
```

Unavailable or evicted source audio returns HTTP 404. A second simultaneous retry of the
same source returns HTTP 409, and a retained pure-embedding or diarization item returns HTTP
422. Retry and download leases keep the source file alive until the active operation finishes,
even if the source row is evicted or capture is disabled meanwhile.

### `GET /api/admin/debug`

Purpose:

- state of the debug switch. Off (the default), no transcript, sender or request path is written anywhere.

```json
{"on": true, "until": 1798480800, "records": "transcripts, sender (IP address), ..."}
```

`until` is a Unix time, `null` while debug is off or on without an end. `records` says what debug records.

### `PUT /api/admin/debug`

Purpose:

- switches debug recording on or off at once; the answer is the new state as above

```json
{"on": true, "hours": 8}
```

`hours` is `1` (default), `8`, `24` or `null` (until it is switched off). `{"on": false}` deletes `logs/debug.log`, the
texts in the history and the retained audio. Anything else is answered with `422`. Without a completed admin session
both routes answer `401`.

### `GET /api/admin/ports`

Purpose:

- the addresses to enter in other programs (shared G3 module `backend/g3_tls.py`, schema 1), `Cache-Control: no-store`

```json
{"schema": 1, "http": {"host": "0.0.0.0", "port": 7861},
 "https": {"enabled": true, "port": 17900, "saved_port": 17900, "default_port": 17861, "error": null}}
```

`enabled` and `error` are those of `GET /v1/tls`: only with `enabled: true` can the HTTPS port be used. `port` is the port in use or, with an error, the one being tried. `saved_port` is the one saved by `PUT`, else `null`; `default_port` applies without it (`G3_TLS_PORT` or HTTP port + 10000). All three are `null` while HTTPS is switched off or its settings are wrong.

### `PUT /api/admin/ports`

Purpose:

- changes the HTTPS port

`{"https_port": 17900}` changes the HTTPS port while the service runs, `{"https_port": null}` goes back to the default. Returns the same as GET once the new port answers and is saved. The old port then takes no new connections; requests that are running there are completed, also this one if it came over the old port. The same port again changes nothing (200). Certificate and CA stay the same. Allowed are whole numbers from 1024 to 65535 except the HTTP port, 9090 and 9091.

Errors leave everything as it was: `{"code": "...", "detail": "<sentence>"}` with 400 `invalid_port`, 409 `port_in_use`, 409 `https_off` (HTTPS is switched off or did not start) or 500 `not_saved`. The HTTP port cannot be changed here.

Without a completed admin session both routes answer `401` or `403`, a `PUT` from another site `403`.

### `GET /api/admin/queue`

Purpose:

- returns the current queue/worker snapshot plus the batches and jobs of the last 5 minutes (without a time limit while
  debug recording is on)
- `last_error` and the `error` of an entry name the error type and code location, not the error text

Response fields currently include:

- `worker_running`
- `queue_size` (chunks still pending across active jobs)
- `pending_buffer_size` (chunks of long jobs waiting for a slot)
- `active_jobs`
- `waiting_jobs`
- `active_batch_id`
- `active_batch_size`
- `active_batch_audio_seconds`
- `active_batch_started_at`
- `active_batch_fast_path`
- `last_batch_completed_at`
- `last_batch_duration_ms`
- `last_error`
- `total_batches_processed`
- `total_segments_processed`
- `jobs` (currently scheduled jobs)
- `recent_batches`
- `recent_jobs`

Job entry fields (`jobs`) currently include:

- `request_id`
- `state` (`active` or `waiting`)
- `is_long`
- `total_chunks`, `completed_chunks`, `pending_chunks`, `inflight_chunks`
- `batch_count`
- `queue_wait_ms` (time until the first batch, or time waited so far)

Recent batch entry fields currently include:

- `batch_id`
- `timestamp`
- `batch_size`
- `audio_seconds`
- `duration_ms`
- `request_ids`
- `unique_request_count`
- `fast_path`
- `status`
- `error` (only on failed batches)

Recent job entry fields (`recent_jobs`) currently include:

- `request_id`
- `status` (`ok`, `error`, `cancelled`, `stopped`)
- `is_long`
- `total_chunks`, `completed_chunks`
- `batch_count`
- `queue_wait_ms`
- `duration_ms`
- `finished_at`
- `error` (only on failed jobs)

### `POST /api/admin/benchmark`

Purpose:

- runs repeated benchmark passes through the active ASR pipeline
- uses the same audio decode path as the public API
- applies the exact-pattern repetition filter after chunk joining; `X-G3-Repetition-Filter: off` disables it for this benchmark request

Content type:

- `multipart/form-data`

Form fields:

- `file` (required): audio or video upload
- `repeat_count` (optional): integer from `1` to `64`, default `1`
- `model_id` (optional): one of the served models, default the default model; any other model is `409` (the benchmark never loads or changes the served models)

Response fields:

- `ok`
- `file_name`
- `workflow`
- `model_id`
- `transcription_language`
- `repeat_count`
- `audio_seconds`
- `total_audio_seconds`
- `chunks_per_run`
- `total_chunks`
- `batches_used`
- `total_wall_time_ms`
- `avg_wall_time_per_run_ms`
- `rtf`
- `transcripts_match`
- `transcript`
- `peak_vram_reserved_mb`
- `peak_vram_allocated_mb`

Workflow values currently used:

- `whisper_chunk_queue`
- `cohere_v2_audio_batch`
- `parakeet_audio_batch`

## Frontend and SPA Delivery

The server also serves the frontend and public landing page:

- `GET /` returns the public landing page
- `GET /admin`
- `GET /admin/`
- `GET /admin/{full_path:path}` return the admin SPA entry
- `GET /{full_path:path}` serves built frontend assets if they exist, otherwise falls back to the landing page

Special case:

- paths under `/api/` are not forwarded to the frontend fallback

## Runtime Notes

- audio is normalized to mono `float32` at `16 kHz`
- direct `soundfile` decode is preferred; `ffmpeg` is the fallback for unsupported formats
- the `ffmpeg` fallback uses a seekable temporary input, so MP4/M4A/MOV containers with metadata at the end are supported
- upload decoding runs outside the async request loop and does not first copy the complete upload into a second in-memory bytes object
- v2 diarization works on the decoded audio in this process; the upload is not sent to another service
- Whisper chunking currently uses the energy-based speech detector
- Cohere uses the active saved language; with `auto` it decodes with its own language identification and, with language detection on, labels the language per request (see [Language detection on Cohere](#language-detection-on-cohere-auto)); the label falls back to `de` when detection is impossible or unavailable
- For Cohere 2.0, the runtime loader completes an incomplete local snapshot (no token needed) before loading from the finished local snapshot.
- transcripts are written to disk (`logs/debug.log`) only while debug recording is on (`PUT /api/admin/debug`)
- optional history debug audio lives under `logs/debug-audio`, is retained only while debug recording is on, and is purged on start, shutdown, setting disable or the end of debug recording; capture time is reported separately and is excluded from pipeline phase timings
- the optional `GENESIS_GPU_LEASE_PATH` file lock can serialize CUDA phases with another colocated GPU process that honours the same lease; without it only each service's in-process locks apply
- Diarisierung und `speaker_turns`: `segmentation_model_path` nennt einen pyannote-segmentation-3.0-Checkpoint (`pytorch_model.bin`); leer sucht der Server ihn im HF-Cache von `local_model_cache_path` (`models--pyannote--speaker-diarization-community-1/snapshots/*/segmentation/pytorch_model.bin`, dann `models--pyannote--segmentation-3.0`), danach in `HF_HUB_CACHE` bzw. `~/.cache/huggingface/hub`. Es wird nie etwas heruntergeladen. Das Modell (rund 6 MB Gewichte) folgt `local_gpu_device`. Der Checkpoint wird mit einem eingeschraenkten Unpickler gelesen, der ausser Tensoren nichts aus der Datei ausfuehrt; ein TorchScript-Archiv (`constants.pkl` oder `code/` im Zip, das `torch.load` sonst an `torch.jit.load` weiterreicht) wird vorher abgelehnt. Die Antwortform der Diarisierung ist die des frueheren G3_DIA `/v2/diarize`. Beim Start wird seg-3.0 geladen und einmal gerechnet und ReDimNet fuer 1,5-s- und 0,75-s-Fenster vorgewaermt, dazu immer die FP16-Kopie von ReDimNet mit ihren drei Fensterformen und die numba-Viterbi-Schleife (ohne numba die bitgleiche numpy-Schleife); mit `speaker_turns_enabled` zusaetzlich MMS_FA (rund 0,6 GB FP16 dauerhaft) und Silero, beide nur aus lokalen Dateien. Alle GPU-Phasen laufen in Scheiben unter der GPU-Sperre (seg-3.0: 128 Chunks, ReDimNet: 64 Fenster je Halten, die Diarisierungsfenster 48 s Audio je Halten), die CPU-Arbeit in Worker-Threads; das Freigeben des CUDA-Pools nach 5 s Ruhe bleibt unveraendert.
