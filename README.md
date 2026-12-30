# Autoclipper

Autoclipper is a local video highlight extractor. It downloads a source link with
yt-dlp, divides the video into configurable 5-10 minute chunks, scores each
second with a tiny local ranker, and exports the best contiguous 2-minute
windows at the source resolution.

No external AI API or cloud inference is used. FFmpeg performs media processing,
and the ranker runs entirely in Python on the local machine.

An optional semantic mode adds local open-source speech, topic, visual, face/
emotion, object, and audio-event models. These models are downloaded once from
their public model repositories and then run completely offline. No API key,
subscription, or paid service is required.

## Requirements

- Python 3.10 or newer
- FFmpeg and FFprobe
- yt-dlp for HTTP(S) URLs

```bash
python3 -m pip install -r requirements.txt
```

For semantic mode:

```bash
python3 -m pip install -r requirements-semantic.txt
```

For the Streamlit front end:

```bash
python3 -m pip install -r requirements-ui.txt
streamlit run streamlit_app.py
```

## Use

```bash
python3 -m autoclipper clip "https://example.com/video" \
  --chunk-duration 300 \
  --clip-duration 120 \
  --output-dir clips
```

The chunk duration must be between 300 and 600 seconds. A local file can be used
instead of a URL:

```bash
python3 -m autoclipper clip /path/to/video.mp4 --output-dir clips
```

## Streamlit front end

The front end uses a warm, Claude-inspired workspace layout and keeps processing
on the local machine. It supports uploaded videos, video URLs, highlight
settings, semantic analysis, face identification, speaker diarization, clip
previews, and MP4 downloads.

```bash
streamlit run streamlit_app.py
```

## Semantic mode

Semantic mode combines the lightweight activity ranker with local models:

- Faster Whisper for speech transcription
- Sentence Transformers for topic relevance
- CLIP for visual concepts, objects, people, faces, and expressions
- AudioSet AST for laughter, applause, cheering, music, speech, and other events
- MTCNN + InceptionResNet face embeddings for named face identification and
  unknown-face clustering
- SpeechBrain ECAPA-TDNN embeddings for named speaker identification and
  unknown-speaker diarization

Use a topic to find moments that discuss it:

```bash
python3 -m autoclipper clip /path/to/video.mp4 \
  --semantic \
  --semantic-topic "product launch" \
  --semantic-device auto \
  --output-dir semantic-clips
```

Without a topic, semantic mode favors visual concepts and recognized audio events:

```bash
python3 -m autoclipper clip /path/to/video.mp4 \
  --semantic \
  --semantic-concepts "happy excited person,a celebration,sports action,funny scene" \
  --output-dir semantic-clips
```

Model weights are cached locally on first use. Set `--semantic-cache` to choose
the cache directory. Use `--semantic-device cpu` for CPU-only hardware or
`--semantic-device cuda` for a CUDA GPU. The default Whisper model is `small`;
use `--semantic-whisper-model large-v3` for higher transcription quality at
much higher memory and compute cost.

Semantic mode uses public open-source model weights. Downloading those weights
requires internet access once; inference does not call a hosted AI API.

### Face identification

Face identification is enabled with `--face-identification`. If no reference
images are supplied, it clusters each unknown face into a stable local identity
such as `unknown_1`. To identify named people, place reference photos in
subdirectories named after each person:

```text
face-references/
  Alice/
    photo-1.jpg
    photo-2.jpg
  Bob/
    photo-1.jpg
```

Then target a person or simply report all identified identities:

```bash
python3 -m autoclipper clip /path/to/video.mp4 \
  --face-identification \
  --face-references face-references \
  --target-person Alice \
  --output-dir alice-clips
```

The face model uses MTCNN for detection and a CASIA-WebFace-trained
InceptionResNet embedding model. It identifies a person by comparing embeddings
to reference photos; it cannot infer a person's name without reference images.

### Speaker diarization and identification

Speaker diarization is enabled with `--speaker-diarization`. It clusters speech
segments into stable local speaker identities. For named speaker matching,
place reference recordings in subdirectories:

```text
speaker-references/
  Alice/
    sample.wav
  Bob/
    sample.wav
```

```bash
python3 -m autoclipper clip /path/to/video.mp4 \
  --speaker-diarization \
  --speaker-references speaker-references \
  --target-speaker Alice \
  --output-dir alice-speaker-clips
```

The speaker model uses SpeechBrain's public ECAPA-TDNN VoxCeleb embedding
model. It can identify a named speaker only when reference voice recordings are
provided. Without references, it assigns stable identities such as `speaker_1`.

The output directory contains `manifest.json`, one high-resolution MP4 per
selected window, and optionally the processing chunks:

```bash
python3 -m autoclipper clip /path/to/video.mp4 --keep-chunks
```

## Local model

The default model is a three-feature logistic ranker:

- Audio RMS level
- Frame-to-frame motion
- Scene-change score

The model is intentionally small and hardware-friendly. It ranks activity but
does not perform semantic understanding such as recognizing a speaker or topic.
For a custom ranking policy, create labeled JSON:

```json
{
  "samples": [
    {"features": [-60.0, 0.0, 0.0], "label": 0.0},
    {"features": [-20.0, 15.0, 0.25], "label": 1.0}
  ]
}
```

Train and use a local model:

```bash
python3 -m autoclipper train labels.json --output custom_ranker.json
python3 -m autoclipper clip /path/to/video.mp4 --model custom_ranker.json
```

The model's feature order is `audio_rms_db`, `motion`, `scene_score`.

Highlight selection uses a stronger local ranking pass after the ranker:

- Rewards sustained activity instead of a single loud or visually dramatic spike
- Requires meaningful audio, motion, or scene content
- Rejects silent/static windows
- Penalizes a static tail, opening credits, and the final portion of a chunk
- Keeps selected clips separate to avoid duplicate highlights
- Uses global selection to choose the best compatible set rather than
  greedily accepting adjacent windows
- Processes overlapping chunks and compares every chunk candidate globally
  before exporting
- Merges duplicate candidates that appear in overlapping chunks and keeps the
  strongest score
- Requires a 30-second minimum gap between clips
- Returns fewer clips when the video length cannot safely fit the requested
  amount

This reduces empty endings and repeated moments. Semantic mode can additionally
rank spoken topics, visual concepts, faces, and speakers.

For semantic mode, model names can be overridden:

```text
--semantic-whisper-model small
--semantic-clip-model openai/clip-vit-base-patch32
--semantic-text-model sentence-transformers/all-MiniLM-L6-v2
--semantic-audio-model MIT/ast-finetuned-audioset-10-10-0.4593
```

The face and speaker models are open-source and do not require API keys or
subscriptions. Their weights are downloaded once and cached locally. The
CASIA-WebFace pretrained face weights may have research-only restrictions;
verify the model and dataset terms before commercial use.

## Quality and hardware

The clip exporter uses the source dimensions and H.264 CRF 18; it does not
upscale a low-resolution source. A longer chunk duration, shorter step, or
multiple clips per chunk increases CPU work. The default 300-second chunks and
10-second candidate step keep processing predictable for modest hardware.

Semantic inference is substantially heavier than activity-only mode. It is
recommended to use CPU `int8` Whisper and a CUDA GPU for CLIP/AST when available.
Face and speaker embedding models also benefit from CUDA, but they can run on
CPU for shorter videos.
