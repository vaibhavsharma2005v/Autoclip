from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .model import HighlightRanker, normalize_features
from .semantic import SemanticScorer
from .video import (
    VideoError,
    chunk_video,
    extract_clip,
    extract_features,
    probe_video,
    resolve_source,
)


@dataclass
class ClipResult:
    path: Path
    chunk_index: int
    start: float
    end: float
    score: float


def score_windows(
    features: list[list[float]],
    model: HighlightRanker,
    *,
    clip_duration: int,
    step: int,
    semantic_scores: list[float] | None = None,
    semantic_weight: float = 0.65,
) -> list[tuple[float, float, float]]:
    activity_scores = [model.predict(feature) for feature in features]
    if semantic_scores is None:
        scores = activity_scores
    else:
        if len(semantic_scores) != len(activity_scores):
            raise ValueError("Semantic and activity scores must have the same length")
        semantic_weight = max(0.0, min(1.0, semantic_weight))
        scores = [
            (1.0 - semantic_weight) * activity + semantic_weight * semantic
            for activity, semantic in zip(activity_scores, semantic_scores)
        ]
    normalized_features = [normalize_features(feature) for feature in features]
    candidates: list[tuple[float, float, float]] = []
    for start in range(0, max(0, len(scores) - clip_duration + 1), step):
        window = scores[start : start + clip_duration]
        if len(window) < clip_duration:
            continue
        ordered = sorted(window)
        average = sum(window) / len(window)
        lower_quartile = ordered[max(0, len(ordered) // 4 - 1)]
        upper_quartile = ordered[min(len(ordered) - 1, (3 * len(ordered)) // 4)]
        peak = ordered[-1]

        raw_window = normalized_features[start : start + clip_duration]
        audio_values = [feature[0] for feature in raw_window]
        motion_values = [feature[1] for feature in raw_window]
        scene_values = [feature[2] for feature in raw_window]
        audio_mean = sum(audio_values) / len(audio_values)
        motion_mean = sum(motion_values) / len(motion_values)
        scene_mean = sum(scene_values) / len(scene_values)
        content_fraction = sum(
            audio > 0.18 or motion > 0.12 or scene > 0.10
            for audio, motion, scene in zip(
                audio_values,
                motion_values,
                scene_values,
            )
        ) / len(raw_window)
        quiet_fraction = sum(
            audio < 0.12 and motion < 0.10
            for audio, motion in zip(audio_values, motion_values)
        ) / len(raw_window)
        tail_length = min(10, len(raw_window))
        tail_static_fraction = sum(
            audio < 0.12 and motion < 0.10
            for audio, motion in zip(
                audio_values[-tail_length:],
                motion_values[-tail_length:],
            )
        ) / tail_length

        sustained_score = (
            0.45 * average
            + 0.25 * lower_quartile
            + 0.20 * upper_quartile
            + 0.10 * peak
        )
        content_score = (
            0.45 * audio_mean
            + 0.35 * motion_mean
            + 0.20 * scene_mean
        )
        score = 0.65 * sustained_score + 0.35 * content_score

        if content_fraction < 0.20:
            score *= 0.25
        elif quiet_fraction > 0.65:
            score *= 0.55
        elif quiet_fraction > 0.45:
            score *= 0.75

        if tail_static_fraction >= 0.70:
            score *= 0.55
        elif tail_static_fraction >= 0.50:
            score *= 0.75

        end_fraction = (start + clip_duration) / len(scores)
        if end_fraction > 0.90:
            score *= 1.0 - 0.45 * (end_fraction - 0.90) / 0.10
        elif end_fraction > 0.82:
            score *= 1.0 - 0.12 * (end_fraction - 0.82) / 0.08

        start_fraction = start / len(scores)
        if start_fraction < 0.04:
            score *= 0.95

        score = max(0.0, min(1.0, score))
        candidates.append((score, float(start), float(start + clip_duration)))
    return candidates


def select_candidates(
    candidates: list[tuple[float, float, float]],
    *,
    clip_duration: int,
    count: int,
) -> list[tuple[float, float, float]]:
    if not candidates or count <= 0:
        return []

    merged: dict[tuple[int, int], tuple[float, float, float]] = {}
    for candidate in candidates:
        key = (int(candidate[1]), int(candidate[2]))
        existing = merged.get(key)
        if existing is None or candidate[0] > existing[0]:
            merged[key] = candidate
    ordered_candidates = sorted(merged.values(), key=lambda candidate: candidate[1])

    minimum_gap = max(30.0, clip_duration * 0.25)
    candidate_count = len(ordered_candidates)
    previous_compatible = [-1] * candidate_count
    for index, candidate in enumerate(ordered_candidates):
        start = candidate[1]
        for previous in range(index - 1, -1, -1):
            if ordered_candidates[previous][2] + minimum_gap <= start:
                previous_compatible[index] = previous
                break

    states: list[list[tuple[float, tuple[int, ...]]]] = [
        [(0.0, ()) for _ in range(count + 1)]
        for _ in range(candidate_count + 1)
    ]
    for index in range(1, candidate_count + 1):
        candidate_index = index - 1
        candidate = ordered_candidates[candidate_index]
        for selected_count in range(count + 1):
            skip = states[index - 1][selected_count]
            take = (0.0, ())
            if selected_count > 0:
                previous = previous_compatible[candidate_index]
                previous_state = states[previous + 1][selected_count - 1]
                take = (
                    previous_state[0] + candidate[0],
                    previous_state[1] + (candidate_index,),
                )
            states[index][selected_count] = (
                take
                if take[0] > skip[0]
                else skip
            )

    best_count = 0
    best_state = states[candidate_count][0]
    for selected_count in range(1, count + 1):
        state = states[candidate_count][selected_count]
        if state[1]:
            best_count = selected_count
            best_state = state
    if best_count == 0:
        return []
    return sorted(
        (ordered_candidates[index] for index in best_state[1]),
        key=lambda candidate: candidate[1],
    )


def select_windows(
    features: list[list[float]],
    model: HighlightRanker,
    *,
    clip_duration: int,
    step: int,
    count: int,
    semantic_scores: list[float] | None = None,
    semantic_weight: float = 0.65,
) -> list[tuple[float, float, float]]:
    candidates = score_windows(
        features,
        model,
        clip_duration=clip_duration,
        step=step,
        semantic_scores=semantic_scores,
        semantic_weight=semantic_weight,
    )
    return select_candidates(
        candidates,
        clip_duration=clip_duration,
        count=count,
    )


def process_video(
    source: str,
    output_dir: str | Path,
    *,
    model_path: str | Path,
    chunk_duration: int = 300,
    clip_duration: int = 120,
    step: int = 10,
    clips_per_chunk: int = 1,
    max_clips: int | None = None,
    keep_chunks: bool = False,
    semantic: SemanticScorer | None = None,
    semantic_concepts: list[str] | None = None,
    semantic_topic: str | None = None,
    semantic_weight: float = 0.65,
    progress_callback: Callable[[str, float], None] | None = None,
    cookie_file: str | None = None,
    cookie_browser: str | None = None,
) -> list[ClipResult]:
    if not 300 <= chunk_duration <= 600:
        raise VideoError("chunk_duration must be between 300 and 600 seconds")
    if clip_duration <= 0 or clip_duration > chunk_duration:
        raise VideoError("clip_duration must be positive and no longer than chunk_duration")
    if step <= 0:
        raise VideoError("step must be positive")
    if clips_per_chunk <= 0:
        raise VideoError("clips_per_chunk must be positive")
    if max_clips is not None and max_clips <= 0:
        raise VideoError("max_clips must be positive")

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = HighlightRanker.load(model_path)
    if progress_callback:
        progress_callback("Preparing source...", 0.02)

    with tempfile.TemporaryDirectory(prefix="autoclipper-") as temp:
        temp_dir = Path(temp)
        resolved_source = resolve_source(
            source,
            temp_dir / "downloads",
            progress_callback,
            cookie_file,
            cookie_browser,
        )
        duration, has_audio = probe_video(
            resolved_source,
            decode_full=True,
        )
        if progress_callback:
            progress_callback("Source ready", 0.08)
        work_dir = temp_dir / "chunks"
        work_dir.mkdir(parents=True, exist_ok=True)
        chunk_output_dir = output / "chunks" if keep_chunks else work_dir
        chunk_output_dir.mkdir(parents=True, exist_ok=True)

        results: list[ClipResult] = []
        global_candidates: list[tuple[float, float, float]] = []
        semantic_evidence: list[dict[str, object]] = []
        chunk_index = 0
        chunk_start = 0.0
        chunk_overlap = min(float(clip_duration), float(chunk_duration) / 2.0)
        chunk_stride = chunk_duration - chunk_overlap
        chunk_count = max(
            1,
            1 + int(max(0.0, duration - clip_duration) // chunk_stride),
        )
        chunk_span = 0.80
        while chunk_start < duration:
            chunk_length = min(float(chunk_duration), duration - chunk_start)
            if chunk_length < clip_duration:
                break

            chunk_path = chunk_output_dir / f"chunk_{chunk_index:04d}.mp4"
            chunk_fraction = chunk_index / chunk_count
            chunk_base = 0.08 + chunk_span * chunk_fraction
            if progress_callback:
                progress_callback(
                    f"Chunk {chunk_index + 1}/{chunk_count}: creating...",
                    chunk_base + 0.03,
                )
            chunk_video(resolved_source, chunk_path, chunk_start, chunk_length)
            if progress_callback:
                progress_callback(
                    f"Chunk {chunk_index + 1}/{chunk_count}: analyzing...",
                    chunk_base + 0.16,
                )
            features = extract_features(chunk_path, chunk_length, has_audio)
            semantic_scores = None
            if semantic is not None:
                if progress_callback:
                    progress_callback(
                        f"Chunk {chunk_index + 1}/{chunk_count}: local AI models...",
                        chunk_base + 0.28,
                    )
                semantic_result = semantic.score_chunk(
                    chunk_path,
                    chunk_length,
                    concepts=semantic_concepts or [],
                    topic=semantic_topic,
                )
                semantic_scores = semantic_result.scores
                semantic_evidence.append(
                    {
                        "chunk_index": chunk_index,
                        "transcript": semantic_result.transcript,
                        "visual_concepts": semantic_result.visual_concepts,
                        "audio_events": semantic_result.audio_events,
                        "faces": semantic_result.faces,
                        "speakers": semantic_result.speakers,
                    }
                )
            candidates = score_windows(
                features,
                model,
                clip_duration=clip_duration,
                step=step,
                semantic_scores=semantic_scores,
                semantic_weight=semantic_weight,
            )
            global_candidates.extend(
                (
                    score,
                    chunk_start + relative_start,
                    chunk_start + relative_end,
                )
                for score, relative_start, relative_end in candidates
            )
            if progress_callback:
                progress_callback(
                    f"Chunk {chunk_index + 1}/{chunk_count}: ranking moments...",
                    chunk_base + 0.48,
                )

            chunk_index += 1
            chunk_start += chunk_stride
            if progress_callback:
                progress_callback(
                    f"Chunk {chunk_index}/{chunk_count}: complete",
                    0.08 + chunk_span * (chunk_index / chunk_count),
                )

        requested_clips = max_clips if max_clips is not None else clips_per_chunk
        windows = select_candidates(
            global_candidates,
            clip_duration=clip_duration,
            count=requested_clips,
        )
        if progress_callback:
            progress_callback("Comparing all chunks...", 0.88)

        for window_index, (score, absolute_start, absolute_end) in enumerate(windows):
            clip_path = output / (
                f"clip_{window_index:02d}_"
                f"{int(absolute_start):06d}_{int(absolute_end):06d}.mp4"
            )
            extract_clip(
                resolved_source,
                clip_path,
                absolute_start,
                absolute_end - absolute_start,
            )
            results.append(
                ClipResult(
                    path=clip_path,
                    chunk_index=0,
                    start=absolute_start,
                    end=absolute_end,
                    score=score,
                )
            )
            if progress_callback:
                progress_callback(
                    f"Exporting highlight {window_index + 1}/{len(windows)}...",
                    0.88 + 0.12 * (window_index + 1) / max(1, len(windows)),
                )

        manifest = {
            "source": source,
            "duration_seconds": duration,
            "chunk_duration_seconds": chunk_duration,
            "clip_duration_seconds": clip_duration,
            "model": str(Path(model_path).resolve()),
            "semantic": semantic is not None,
            "semantic_topic": semantic_topic,
            "semantic_weight": semantic_weight,
            "semantic_evidence": semantic_evidence,
            "clips": [
                {
                    "path": str(result.path),
                    "chunk_index": result.chunk_index,
                    "start_seconds": result.start,
                    "end_seconds": result.end,
                    "score": result.score,
                }
                for result in results
            ],
        }
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        if progress_callback:
            progress_callback("Finished", 1.0)
        return results
