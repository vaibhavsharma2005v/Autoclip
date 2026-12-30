from __future__ import annotations

import io
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .identity import FaceIdentifier, SpeakerIdentifier
from .video import require_tool

DEFAULT_CONCEPTS = [
    "a happy excited person",
    "a sad person",
    "an angry person",
    "a person speaking",
    "sports action",
    "a celebration",
    "a comedy or funny scene",
    "an interesting object or close-up",
]


@dataclass
class SemanticChunkResult:
    scores: list[float]
    transcript: str
    visual_concepts: list[str]
    audio_events: list[str]
    faces: list[dict[str, object]]
    speakers: list[dict[str, object]]


@dataclass
class SemanticConfig:
    device: str = "auto"
    cache_dir: str | None = None
    whisper_model: str = "small"
    clip_model: str = "openai/clip-vit-base-patch32"
    text_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    audio_model: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    visual_step: int = 5
    audio_step: int = 5
    semantic_mode: bool = True
    face_identification: bool = False
    face_references: str | None = None
    target_person: str | None = None
    speaker_diarization: bool = False
    speaker_references: str | None = None
    target_speaker: str | None = None


def _resolve_device(requested: str) -> tuple[str, str]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Semantic mode requires optional dependencies. "
            "Install with: pip install -r requirements-semantic.txt"
        ) from exc

    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested not in {"cpu", "cuda"}:
        raise ValueError("semantic device must be 'auto', 'cpu', or 'cuda'")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    compute_type = "float16" if requested == "cuda" else "int8"
    return requested, compute_type


def _fill_samples(values: dict[int, float], duration: int) -> list[float]:
    if not values:
        return [0.0] * duration
    result: list[float] = []
    known = sorted(values)
    for second in range(duration):
        candidates = [timestamp for timestamp in known if timestamp <= second]
        timestamp = candidates[-1] if candidates else known[0]
        result.append(values[timestamp])
    return result


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class SemanticScorer:
    def __init__(self, config: SemanticConfig | None = None) -> None:
        self.config = config or SemanticConfig()
        self.device, self.compute_type = _resolve_device(self.config.device)
        self._whisper = None
        self._clip_model = None
        self._clip_processor = None
        self._text_model = None
        self._audio_classifier = None
        self._face_identifier = None
        self._speaker_identifier = None

    def _load_whisper(self):
        if self._whisper is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "faster-whisper is required for semantic mode"
                ) from exc
            self._whisper = WhisperModel(
                self.config.whisper_model,
                device=self.device,
                compute_type=self.compute_type,
                download_root=self.config.cache_dir,
            )
        return self._whisper

    def _load_clip(self):
        if self._clip_model is None:
            try:
                from transformers import CLIPModel, CLIPProcessor
            except ImportError as exc:
                raise RuntimeError(
                    "transformers is required for semantic mode"
                ) from exc
            self._clip_processor = CLIPProcessor.from_pretrained(
                self.config.clip_model,
                cache_dir=self.config.cache_dir,
            )
            self._clip_model = CLIPModel.from_pretrained(
                self.config.clip_model,
                cache_dir=self.config.cache_dir,
            ).to(self.device)
        return self._clip_model, self._clip_processor

    def _load_text_model(self):
        if self._text_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for semantic mode"
                ) from exc
            self._text_model = SentenceTransformer(
                self.config.text_model,
                device=self.device,
                cache_folder=self.config.cache_dir,
            )
        return self._text_model

    def _load_audio_classifier(self):
        if self._audio_classifier is None:
            try:
                from transformers import pipeline
            except ImportError as exc:
                raise RuntimeError(
                    "transformers is required for semantic mode"
                ) from exc
            device = 0 if self.device == "cuda" else -1
            self._audio_classifier = pipeline(
                "audio-classification",
                model=self.config.audio_model,
                device=device,
                model_kwargs={"cache_dir": self.config.cache_dir},
            )
        return self._audio_classifier

    def _load_face_identifier(self):
        if self._face_identifier is None:
            self._face_identifier = FaceIdentifier(
                device=self.device,
                cache_dir=self.config.cache_dir,
            )
        return self._face_identifier

    def _load_speaker_identifier(self):
        if self._speaker_identifier is None:
            self._speaker_identifier = SpeakerIdentifier(
                device=self.device,
                cache_dir=self.config.cache_dir,
            )
        return self._speaker_identifier

    def _transcribe(self, path: Path) -> tuple[str, list[tuple[float, float, str]]]:
        model = self._load_whisper()
        segments, _ = model.transcribe(
            str(path),
            vad_filter=True,
            word_timestamps=False,
        )
        parsed = [
            (float(segment.start), float(segment.end), segment.text.strip())
            for segment in segments
            if segment.text.strip()
        ]
        return " ".join(text for _, _, text in parsed), parsed

    def _topic_scores(
        self,
        topic: str | None,
        segments: Sequence[tuple[float, float, str]],
        duration: int,
    ) -> list[float]:
        if not topic or not segments:
            return [0.0] * duration

        import numpy as np

        model = self._load_text_model()
        texts = [segment[2] for segment in segments]
        embeddings = model.encode(
            [topic, *texts],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        similarities = np.dot(embeddings[1:], embeddings[0])
        scores = [0.0] * duration
        for (start, end, _), similarity in zip(segments, similarities):
            score = _clamp((float(similarity) + 1.0) / 2.0)
            for second in range(int(start), min(duration, int(end + 0.999))):
                scores[second] = max(scores[second], score)
        return scores

    def _extract_frame(self, path: Path, second: float):
        result = subprocess.run(
            [
                require_tool("ffmpeg"),
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{second:.3f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ],
            check=False,
            capture_output=True,
        )
        if result.returncode != 0 or not result.stdout:
            return None
        try:
            from PIL import Image

            return Image.open(io.BytesIO(result.stdout)).convert("RGB")
        except (ImportError, OSError):
            return None

    def _visual_scores(
        self,
        path: Path,
        duration: int,
        concepts: Sequence[str],
    ) -> tuple[list[float], list[str]]:
        if not concepts:
            return [0.0] * duration, []

        import torch

        model, processor = self._load_clip()
        prompts = [*concepts, "a blank or static scene", "low quality video"]
        frame_values: dict[int, float] = {}
        matched_concepts: set[str] = set()
        step = max(1, self.config.visual_step)

        for second in range(0, duration, step):
            frame = self._extract_frame(path, float(second))
            if frame is None:
                continue
            inputs = processor(
                text=prompts,
                images=frame,
                return_tensors="pt",
                padding=True,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.inference_mode():
                logits = model(**inputs).logits_per_image[0]
                probabilities = logits.softmax(dim=0).detach().cpu().tolist()
            concept_probabilities = probabilities[: len(concepts)]
            best_index = max(range(len(concepts)), key=concept_probabilities.__getitem__)
            frame_values[second] = _clamp(concept_probabilities[best_index])
            matched_concepts.add(concepts[best_index])

        return _fill_samples(frame_values, duration), sorted(matched_concepts)

    def _audio_scores(
        self,
        path: Path,
        duration: int,
    ) -> tuple[list[float], list[str]]:
        classifier = self._load_audio_classifier()
        event_names = {
            "laugh",
            "applause",
            "cheer",
            "crowd",
            "music",
            "speech",
            "yell",
            "scream",
            "sing",
        }
        scores: dict[int, float] = {}
        matched_events: set[str] = set()

        step = max(1, self.config.audio_step)
        for second in range(0, duration, step):
            result = subprocess.run(
                [
                    require_tool("ffmpeg"),
                    "-nostdin",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    str(second),
                    "-t",
                    str(step),
                    "-i",
                    str(path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    "-",
                ],
                check=False,
                capture_output=True,
            )
            if result.returncode != 0 or not result.stdout:
                continue
            try:
                import numpy as np
                import soundfile as sf

                audio, sample_rate = sf.read(io.BytesIO(result.stdout), dtype="float32")
                if len(audio) == 0:
                    continue
                predictions = classifier(
                    {"array": np.asarray(audio), "sampling_rate": sample_rate}
                )
            except (ImportError, OSError, ValueError):
                continue

            event_scores = []
            for prediction in predictions:
                label = prediction["label"].lower()
                if any(event in label for event in event_names):
                    event_scores.append(float(prediction["score"]))
                    matched_events.add(prediction["label"])
            if event_scores:
                scores[second] = max(event_scores)

        return _fill_samples(scores, duration), sorted(matched_events)

    def _face_scores(
        self,
        path: Path,
        duration: int,
    ) -> tuple[list[float], list[dict[str, object]]]:
        if not self.config.face_identification:
            return [0.0] * duration, []
        identifier = self._load_face_identifier()
        references = (
            identifier.load_references(self.config.face_references)
            if self.config.face_references
            else None
        )
        scores, evidence = identifier.identify_video(
            path,
            duration,
            references=references,
            target_person=self.config.target_person,
        )
        return scores, [
            {
                "start": item.start,
                "end": item.end,
                "identity": item.identity,
                "confidence": item.confidence,
            }
            for item in evidence
        ]

    def _speaker_scores(
        self,
        path: Path,
        segments: Sequence[tuple[float, float, str]],
        duration: int,
    ) -> tuple[list[float], list[dict[str, object]]]:
        if not self.config.speaker_diarization:
            return [0.0] * duration, []
        identifier = self._load_speaker_identifier()
        references = (
            identifier.load_references(self.config.speaker_references)
            if self.config.speaker_references
            else None
        )
        scores, evidence = identifier.identify_segments(
            path,
            segments,
            references=references,
            target_speaker=self.config.target_speaker,
        )
        if len(scores) < duration:
            scores.extend([0.0] * (duration - len(scores)))
        return scores[:duration], [
            {
                "start": item.start,
                "end": item.end,
                "identity": item.identity,
                "confidence": item.confidence,
            }
            for item in evidence
        ]

    def score_chunk(
        self,
        path: str | Path,
        duration: float,
        *,
        concepts: Sequence[str] = DEFAULT_CONCEPTS,
        topic: str | None = None,
    ) -> SemanticChunkResult:
        video_path = Path(path)
        seconds = max(1, int(duration + 0.999))
        transcript = ""
        segments: list[tuple[float, float, str]] = []
        if self.config.semantic_mode or self.config.speaker_diarization:
            transcript, segments = self._transcribe(video_path)

        topic_scores = [0.0] * seconds
        visual_scores = [0.0] * seconds
        visual_concepts: list[str] = []
        audio_scores = [0.0] * seconds
        audio_events: list[str] = []
        if self.config.semantic_mode:
            topic_scores = self._topic_scores(topic, segments, seconds)
            visual_scores, visual_concepts = self._visual_scores(
                video_path,
                seconds,
                concepts,
            )
            audio_scores, audio_events = self._audio_scores(video_path, seconds)
        face_scores, faces = self._face_scores(video_path, seconds)
        speaker_scores, speakers = self._speaker_scores(
            video_path,
            segments,
            seconds,
        )

        scores: list[float] = []
        for second in range(seconds):
            if topic:
                score = (
                    0.35 * topic_scores[second]
                    + 0.30 * visual_scores[second]
                    + 0.10 * audio_scores[second]
                    + 0.15 * face_scores[second]
                    + 0.10 * speaker_scores[second]
                )
            else:
                score = (
                    0.50 * visual_scores[second]
                    + 0.20 * audio_scores[second]
                    + 0.15 * face_scores[second]
                    + 0.15 * speaker_scores[second]
                )
            scores.append(_clamp(score))

        return SemanticChunkResult(
            scores=scores,
            transcript=transcript,
            visual_concepts=visual_concepts,
            audio_events=audio_events,
            faces=faces,
            speakers=speakers,
        )
