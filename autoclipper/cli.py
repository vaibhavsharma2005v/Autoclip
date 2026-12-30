from __future__ import annotations

import argparse
from pathlib import Path

from .model import load_training_samples, train_ranker
from .pipeline import process_video
from .semantic import DEFAULT_CONCEPTS, SemanticConfig, SemanticScorer


def default_model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / "highlight_ranker.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autoclipper",
        description="Create local, API-free video highlights with FFmpeg.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    clip_parser = subparsers.add_parser("clip", help="Clip a local file or URL")
    clip_parser.add_argument("source", help="Local video path or HTTP(S) URL")
    clip_parser.add_argument("--output-dir", default="clips")
    clip_parser.add_argument("--model", default=str(default_model_path()))
    clip_parser.add_argument("--chunk-duration", type=int, default=300)
    clip_parser.add_argument("--clip-duration", type=int, default=120)
    clip_parser.add_argument("--step", type=int, default=10)
    clip_parser.add_argument("--clips-per-chunk", type=int, default=1)
    clip_parser.add_argument("--keep-chunks", action="store_true")
    clip_parser.add_argument(
        "--cookies",
        help="Netscape-format cookies file for authenticated links",
    )
    clip_parser.add_argument(
        "--cookies-from-browser",
        help="Browser cookies, e.g. firefox:/path/to/profile or auto",
    )
    clip_parser.add_argument(
        "--semantic",
        action="store_true",
        help="Enable local open-source semantic models",
    )
    clip_parser.add_argument("--semantic-topic")
    clip_parser.add_argument(
        "--semantic-concepts",
        default=",".join(DEFAULT_CONCEPTS),
        help="Comma-separated visual concepts for CLIP to recognize",
    )
    clip_parser.add_argument("--semantic-device", choices=["auto", "cpu", "cuda"], default="auto")
    clip_parser.add_argument("--semantic-cache")
    clip_parser.add_argument("--semantic-whisper-model", default="small")
    clip_parser.add_argument("--semantic-clip-model", default="openai/clip-vit-base-patch32")
    clip_parser.add_argument(
        "--semantic-text-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    clip_parser.add_argument(
        "--semantic-audio-model",
        default="MIT/ast-finetuned-audioset-10-10-0.4593",
    )
    clip_parser.add_argument("--semantic-weight", type=float, default=0.65)
    clip_parser.add_argument(
        "--face-identification",
        action="store_true",
        help="Cluster unknown faces and identify named reference faces",
    )
    clip_parser.add_argument("--face-references")
    clip_parser.add_argument("--target-person")
    clip_parser.add_argument(
        "--speaker-diarization",
        action="store_true",
        help="Cluster speakers and identify named reference voices",
    )
    clip_parser.add_argument("--speaker-references")
    clip_parser.add_argument("--target-speaker")

    train_parser = subparsers.add_parser("train", help="Train the local ranker")
    train_parser.add_argument("samples", help="JSON file containing labeled samples")
    train_parser.add_argument("--output", default="highlight_ranker.json")
    train_parser.add_argument("--epochs", type=int, default=500)
    train_parser.add_argument("--learning-rate", type=float, default=0.1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        model = train_ranker(
            load_training_samples(args.samples),
            epochs=args.epochs,
            learning_rate=args.learning_rate,
        )
        model.save(args.output)
        print(f"Saved local ranker: {args.output}")
        return 0

    semantic = None
    if args.semantic or args.face_identification or args.speaker_diarization:
        semantic = SemanticScorer(
            SemanticConfig(
                device=args.semantic_device,
                cache_dir=args.semantic_cache,
                whisper_model=args.semantic_whisper_model,
                clip_model=args.semantic_clip_model,
                text_model=args.semantic_text_model,
                audio_model=args.semantic_audio_model,
                semantic_mode=args.semantic,
                face_identification=args.face_identification,
                face_references=args.face_references,
                target_person=args.target_person,
                speaker_diarization=args.speaker_diarization,
                speaker_references=args.speaker_references,
                target_speaker=args.target_speaker,
            )
        )

    concepts = [concept.strip() for concept in args.semantic_concepts.split(",") if concept.strip()]
    results = process_video(
        args.source,
        args.output_dir,
        model_path=args.model,
        chunk_duration=args.chunk_duration,
        clip_duration=args.clip_duration,
        step=args.step,
        clips_per_chunk=args.clips_per_chunk,
        keep_chunks=args.keep_chunks,
        cookie_file=args.cookies,
        cookie_browser=args.cookies_from_browser,
        semantic=semantic,
        semantic_concepts=concepts,
        semantic_topic=args.semantic_topic,
        semantic_weight=args.semantic_weight,
    )
    print(f"Created {len(results)} clip(s)")
    for result in results:
        print(f"{result.path} ({result.start:.1f}s-{result.end:.1f}s, score={result.score:.3f})")
    return 0 