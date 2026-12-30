from __future__ import annotations

import io
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .video import require_tool


def _normalize(values):
    import numpy as np

    array = np.asarray(values, dtype="float32")
    norm = float(np.linalg.norm(array))
    if norm == 0:
        return array
    return array / norm


def cosine_similarity(left, right) -> float:
    import numpy as np

    return float(np.dot(_normalize(left), _normalize(right)))


def cluster_embeddings(
    embeddings: Sequence,
    threshold: float = 0.75,
) -> list[int]:
    if not embeddings:
        return []
    centers = []
    labels = []
    for embedding in embeddings:
        best_label = -1
        best_similarity = -1.0
        for label, center in enumerate(centers):
            similarity = cosine_similarity(embedding, center)
            if similarity > best_similarity:
                best_similarity = similarity
                best_label = label
        if best_similarity >= threshold:
            labels.append(best_label)
            centers[best_label] = _normalize(
                [
                    left + right
                    for left, right in zip(centers[best_label], embedding)
                ]
            )
        else:
            labels.append(len(centers))
            centers.append(_normalize(embedding))
    return labels


def _extract_frame(path: Path, second: float):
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


def _extract_audio(path: Path, start: float, duration: float) -> bytes | None:
    result = subprocess.run(
        [
            require_tool("ffmpeg"),
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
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
        return None
    return result.stdout


@dataclass
class IdentityEvidence:
    start: float
    end: float
    identity: str
    confidence: float


class FaceIdentifier:
    def __init__(
        self,
        *,
        device: str,
        cache_dir: str | None,
        threshold: float = 0.75,
    ) -> None:
        self.device = device
        self.cache_dir = cache_dir
        self.threshold = threshold
        self._mtcnn = None
        self._resnet = None

    def _load(self):
        if self._resnet is not None:
            return self._mtcnn, self._resnet
        try:
            from facenet_pytorch import MTCNN, InceptionResnetV1
        except ImportError as exc:
            raise RuntimeError(
                "Face identification requires facenet-pytorch. "
                "Install requirements-semantic.txt."
            ) from exc

        if self.cache_dir:
            import torch

            torch.hub.set_dir(str(Path(self.cache_dir).expanduser()))
        self._mtcnn = MTCNN(
            image_size=160,
            margin=20,
            keep_all=True,
            device=self.device,
        )
        self._resnet = InceptionResnetV1(pretrained="casia-webface").eval().to(
            self.device
        )
        return self._mtcnn, self._resnet

    def _embed_image(self, image):
        import torch

        mtcnn, resnet = self._load()
        faces = mtcnn(image)
        if faces is None:
            return []
        if faces.ndim == 3:
            faces = faces.unsqueeze(0)
        with torch.inference_mode():
            embeddings = resnet(faces.to(self.device))
        return [_normalize(embedding.detach().cpu().tolist()) for embedding in embeddings]

    def load_references(self, directory: str | Path) -> dict[str, list]:
        reference_dir = Path(directory).expanduser().resolve()
        if not reference_dir.is_dir():
            raise ValueError(f"Face reference directory not found: {reference_dir}")

        references: dict[str, list] = {}
        image_suffixes = {".jpg", ".jpeg", ".png", ".webp"}
        image_paths = sorted(
            path
            for path in reference_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in image_suffixes
        )
        if not image_paths:
            raise ValueError(f"No face reference images found in {reference_dir}")

        from PIL import Image

        for image_path in image_paths:
            identity = (
                image_path.parent.name
                if image_path.parent != reference_dir
                else image_path.stem
            )
            try:
                image = Image.open(image_path).convert("RGB")
            except OSError as exc:
                raise ValueError(f"Could not read face reference {image_path}") from exc
            embeddings = self._embed_image(image)
            if embeddings:
                references.setdefault(identity, []).extend(embeddings)
        if not references:
            raise ValueError("No faces were detected in the reference images")
        return references

    def identify_video(
        self,
        path: Path,
        duration: int,
        *,
        references: dict[str, list] | None = None,
        target_person: str | None = None,
        step: int = 5,
    ) -> tuple[list[float], list[IdentityEvidence]]:
        reference_embeddings = references or {}
        detections: list[tuple[int, object]] = []
        for second in range(0, duration, max(1, step)):
            frame = _extract_frame(path, float(second))
            if frame is None:
                continue
            for embedding in self._embed_image(frame):
                detections.append((second, embedding))

        if not detections:
            return [0.0] * duration, []

        labels = cluster_embeddings(
            [embedding for _, embedding in detections],
            threshold=self.threshold,
        )
        identity_names = []
        for embedding in [embedding for _, embedding in detections]:
            best_name = "unknown"
            best_similarity = -1.0
            for name, named_embeddings in reference_embeddings.items():
                similarity = max(
                    cosine_similarity(embedding, reference)
                    for reference in named_embeddings
                )
                if similarity > best_similarity:
                    best_name = name
                    best_similarity = similarity
            if best_similarity < self.threshold:
                best_name = "unknown"
            identity_names.append(best_name)

        unknown_count = 0
        unknown_names: dict[int, str] = {}
        for index, (label, name) in enumerate(zip(labels, identity_names)):
            if name == "unknown" and label not in unknown_names:
                unknown_count += 1
                unknown_names[label] = f"unknown_{unknown_count}"
            if name == "unknown":
                identity_names[index] = unknown_names[label]

        evidence = []
        scores = [0.0] * duration
        for (second, embedding), label, name in zip(detections, labels, identity_names):
            if name == "unknown":
                name = unknown_names[label]
            if target_person and name != target_person:
                score = 0.0
            else:
                score = 0.75
            for second_index in range(second, min(duration, second + step)):
                scores[second_index] = max(scores[second_index], score)
            evidence.append(
                IdentityEvidence(
                    start=float(second),
                    end=float(min(duration, second + step)),
                    identity=name,
                    confidence=score,
                )
            )
        return scores, evidence


class SpeakerIdentifier:
    def __init__(
        self,
        *,
        device: str,
        cache_dir: str | None,
        threshold: float = 0.75,
    ) -> None:
        self.device = device
        self.cache_dir = cache_dir
        self.threshold = threshold
        self._encoder = None

    def _load(self):
        if self._encoder is not None:
            return self._encoder
        try:
            from speechbrain.pretrained import EncoderClassifier
        except ImportError as exc:
            raise RuntimeError(
                "Speaker diarization requires speechbrain. "
                "Install requirements-semantic.txt."
            ) from exc

        savedir = str(
            (
                Path(self.cache_dir).expanduser()
                if self.cache_dir
                else Path.home() / ".cache" / "autoclipper"
            )
            / "speechbrain"
        )
        self._encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=savedir,
            run_opts={"device": self.device},
        )
        return self._encoder

    def _embed_wav(self, wav: bytes):
        import numpy as np
        import soundfile as sf
        import torch

        audio, _sample_rate = sf.read(io.BytesIO(wav), dtype="float32")
        if len(audio) == 0:
            return None
        tensor = torch.from_numpy(np.asarray(audio)).to(self.device)
        tensor = tensor.unsqueeze(0)
        with torch.inference_mode():
            embedding = self._load().encode_batch(tensor)
        return _normalize(embedding.squeeze().detach().cpu().tolist())

    def load_references(self, directory: str | Path) -> dict[str, list]:
        reference_dir = Path(directory).expanduser().resolve()
        if not reference_dir.is_dir():
            raise ValueError(f"Speaker reference directory not found: {reference_dir}")
        references: dict[str, list] = {}
        for path in sorted(reference_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".wav", ".flac", ".ogg"}:
                continue
            identity = (
                path.parent.name
                if path.parent != reference_dir
                else path.stem
            )
            wav = path.read_bytes()
            embedding = self._embed_wav(wav)
            if embedding is not None:
                references.setdefault(identity, []).append(embedding)
        if not references:
            raise ValueError("No usable speaker reference audio found")
        return references

    def identify_segments(
        self,
        path: Path,
        segments: Sequence[tuple[float, float, str]],
        *,
        references: dict[str, list] | None = None,
        target_speaker: str | None = None,
    ) -> tuple[list[float], list[IdentityEvidence]]:
        reference_embeddings = references or {}
        embeddings = []
        valid_segments = []
        for start, end, _ in segments:
            wav = _extract_audio(path, start, max(0.1, end - start))
            if wav is None:
                continue
            embedding = self._embed_wav(wav)
            if embedding is not None:
                embeddings.append(embedding)
                valid_segments.append((start, end))

        if not embeddings:
            return [0.0] * int(max([end for _, end, _ in segments], default=0.0) + 0.999), []

        labels = cluster_embeddings(embeddings, threshold=self.threshold)
        unknown_names: dict[int, str] = {}
        unknown_count = 0
        evidence = []
        duration = int(max(end for _, end in valid_segments) + 0.999)
        scores = [0.0] * duration
        for (start, end), embedding, label in zip(valid_segments, embeddings, labels):
            best_name = "unknown"
            best_similarity = -1.0
            for name, named_embeddings in reference_embeddings.items():
                similarity = max(
                    cosine_similarity(embedding, reference)
                    for reference in named_embeddings
                )
                if similarity > best_similarity:
                    best_name = name
                    best_similarity = similarity
            if best_similarity < self.threshold:
                if label not in unknown_names:
                    unknown_count += 1
                    unknown_names[label] = f"speaker_{unknown_count}"
                best_name = unknown_names[label]

            score = 0.75 if not target_speaker or best_name == target_speaker else 0.0
            for second in range(int(start), min(duration, int(end + 0.999))):
                scores[second] = max(scores[second], score)
            evidence.append(
                IdentityEvidence(
                    start=start,
                    end=end,
                    identity=best_name,
                    confidence=score,
                )
            )
        return scores, evidence
