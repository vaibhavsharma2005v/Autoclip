from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

from .cli import default_model_path
from .pipeline import process_video
from .semantic import DEFAULT_CONCEPTS, SemanticConfig, SemanticScorer
from .video import VideoError


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --accent: #6259d9;
            --accent-dark: #4d45bd;
            --ink: #182033;
            --muted: #64748b;
            --canvas: #f8fafc;
            --panel: #ffffff;
            --panel-soft: #f1f5f9;
            --hero-start: #eef2ff;
            --hero-end: #ecfeff;
            --border: #dbe4ee;
            --shadow: 0 18px 48px rgba(47, 65, 105, .10);
        }
        .stApp { background: var(--canvas); color: var(--ink); }
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none;
        }
        .block-container {
            max-width: 980px;
            padding-top: 2.2rem;
            padding-bottom: 4rem;
        }
        h1, h2, h3, p, label, span, div { color: var(--ink); }
        h1 { font-size: 2.45rem !important; font-weight: 560 !important; letter-spacing: -0.045em; }
        h2 { font-size: 1.45rem !important; font-weight: 560 !important; }
        h3 { font-size: 1.05rem !important; font-weight: 560 !important; }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { visibility: hidden; }
        [data-testid="stFooter"] { visibility: hidden; }
        .brand {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin-bottom: 1.8rem;
            font-size: 1.03rem;
            font-weight: 650;
            letter-spacing: -0.015em;
        }
        .brand-mark {
            display: grid;
            place-items: center;
            width: 2rem;
            height: 2rem;
            border-radius: 0.62rem;
            background: var(--accent);
            color: white;
            font-size: 0.82rem;
        }
        .hero {
            margin: 1.2rem 0 1.6rem;
            padding: 2.2rem;
            border: 1px solid var(--border);
            border-radius: 1.25rem;
            background:
                radial-gradient(circle at 92% 10%, rgba(99,102,241,.16), transparent 31%),
                linear-gradient(125deg, var(--hero-start), var(--hero-end));
            box-shadow: var(--shadow);
        }
        .hero-title {
            margin: .35rem 0 .7rem;
            color: var(--ink);
            font-size: 2.55rem;
            font-weight: 650;
            line-height: 1.12;
            letter-spacing: -.045em;
        }
        .hero-kicker {
            color: var(--accent-dark);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: .08em;
            text-transform: uppercase;
        }
        .hero p {
            max-width: 690px;
            color: #475569;
            line-height: 1.65;
            font-size: 1.02rem;
        }
        .card {
            margin: 0.75rem 0 1.25rem;
            padding: 1.15rem 1.25rem;
            border: 1px solid var(--border);
            border-radius: 1rem;
            background: var(--panel);
            box-shadow: 0 8px 24px rgba(55,42,31,.05);
        }
        .card-title {
            margin: 0 0 0.25rem;
            font-size: 1.05rem;
            font-weight: 620;
        }
        .card-meta {
            color: var(--muted);
            font-size: .86rem;
        }
        .workspace {
            margin: 1.1rem 0 1.7rem;
            padding: 1.35rem;
            border: 1px solid var(--border);
            border-radius: 1.2rem;
            background: var(--panel);
            box-shadow: var(--shadow);
        }
        .workspace-title {
            margin-bottom: .35rem;
            font-size: 1.15rem;
            font-weight: 650;
        }
        .workspace-note {
            margin-bottom: 1.15rem;
            color: var(--muted);
            font-size: .88rem;
        }
        .source-switch {
            display: inline-flex;
            gap: .35rem;
            margin: .15rem 0 .85rem;
            padding: .28rem;
            border: 1px solid var(--border);
            border-radius: .85rem;
            background: var(--panel-soft);
        }
        .process-card {
            margin: 1rem 0;
            padding: 1.1rem 1.2rem;
            border: 1px solid var(--border);
            border-radius: 1rem;
            background: var(--panel);
            box-shadow: 0 10px 28px rgba(47,65,105,.08);
        }
        .process-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: .8rem;
        }
        .process-title {
            font-size: .92rem;
            font-weight: 650;
        }
        .process-current {
            color: var(--muted);
            font-size: .82rem;
        }
        .process-row {
            display: grid;
            grid-template-columns: 1fr 3.2rem;
            align-items: center;
            gap: .72rem;
        }
        .process-track {
            height: .62rem;
            overflow: hidden;
            border-radius: 999px;
            background: #e7eaf1;
        }
        .process-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #6259d9, #8b5cf6);
            transition: width .22s ease;
        }
        .process-percent {
            color: var(--accent-dark);
            font-size: .82rem;
            font-weight: 700;
            text-align: right;
        }
        .process-steps {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: .55rem;
            margin-top: .95rem;
        }
        .process-step {
            display: flex;
            align-items: center;
            gap: .42rem;
            color: var(--muted);
            font-size: .75rem;
        }
        .process-dot {
            width: .48rem;
            height: .48rem;
            flex: 0 0 auto;
            border: 2px solid #b9c2d0;
            border-radius: 50%;
            background: var(--panel);
        }
        .process-step.done {
            color: #3f7a59;
        }
        .process-step.done .process-dot {
            border-color: #4d966c;
            background: #4d966c;
        }
        .process-step.active {
            color: var(--accent-dark);
            font-weight: 650;
        }
        .process-step.active .process-dot {
            border-color: var(--accent);
            background: var(--accent);
            box-shadow: 0 0 0 3px rgba(98,89,217,.14);
        }
        .stButton > button, .stFormSubmitButton > button {
            border-radius: .72rem;
            border: 1px solid var(--border);
            background: var(--panel);
            color: var(--ink);
            font-weight: 590;
            padding: .58rem 1rem;
        }
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {
            border: 1px solid var(--accent);
            background: var(--accent);
            color: white;
        }
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {
            border-color: var(--accent-dark);
            background: var(--accent-dark);
            color: white;
        }
        [data-testid="stMetric"] {
            padding: 1rem;
            border: 1px solid var(--border);
            border-radius: .9rem;
            background: var(--panel);
        }
        [data-testid="stFileUploader"] {
            border: 1px dashed #aebed1;
            border-radius: .85rem;
            background: var(--panel-soft);
        }
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background: var(--panel-soft);
            color: var(--ink);
            border-color: var(--border);
        }
        div[data-baseweb="radio"] label {
            padding: .5rem .75rem;
            border-radius: .65rem;
        }
        [data-testid="stRadio"] div[role="radiogroup"] {
            gap: .45rem;
        }
        [data-testid="stRadio"] label {
            padding: .48rem .72rem;
            border: 1px solid var(--border);
            border-radius: .7rem;
            background: var(--panel);
        }
        [data-testid="stRadio"] label:has(input:checked) {
            border-color: var(--accent);
            background: #eef2ff;
        }
        [data-testid="stSlider"] div[data-baseweb="slider"] > div {
            color: var(--accent);
        }
        [data-testid="stVideo"] {
            border-radius: .9rem;
            overflow: hidden;
        }
        [data-testid="stProgress"] > div > div {
            background: var(--accent);
        }
        div[data-testid="stStatusWidget"] {
            border-radius: .9rem;
            border: 1px solid var(--border);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _workspace() -> Path:
    if "workspace" not in st.session_state:
        st.session_state.workspace = Path(tempfile.mkdtemp(prefix="autoclipper-ui-"))
    return st.session_state.workspace


def _save_uploaded(source: object, name: str) -> Path:
    destination = _workspace() / "input" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(source.getvalue())
    return destination


def _save_references(files: list[object], person: str, kind: str) -> Path:
    if not files:
        raise ValueError(f"Upload at least one {kind} reference file")
    if not person.strip():
        raise ValueError(f"Enter a person name for the {kind} reference files")
    destination = _workspace() / "references" / kind / person.strip()
    destination.mkdir(parents=True, exist_ok=True)
    for uploaded in files:
        target = destination / Path(uploaded.name).name
        target.write_bytes(uploaded.getvalue())
    return destination


def _format_seconds(seconds: float) -> str:
    minutes, remainder = divmod(int(seconds), 60)
    return f"{minutes:02d}:{remainder:02d}"


def _progress_markup(message: str, fraction: float, active_step: int) -> str:
    percent = int(max(0.0, min(1.0, fraction)) * 100)
    labels = ["Prepare", "Analyze", "Rank", "Export"]
    steps = []
    for index, label in enumerate(labels):
        state = "done" if index < active_step else "active" if index == active_step else ""
        steps.append(
            f'<div class="process-step {state}">'
            f'<span class="process-dot"></span><span>{label}</span></div>'
        )
    return (
        '<div class="process-card">'
        '<div class="process-heading">'
        '<span class="process-title">Local processing</span>'
        f'<span class="process-current">{message}</span>'
        '</div>'
        '<div class="process-row">'
        '<div class="process-track"><div class="process-fill" '
        f'style="width:{percent}%"></div></div>'
        f'<span class="process-percent">{percent}%</span>'
        '</div>'
        f'<div class="process-steps">{"".join(steps)}</div>'
        '</div>'
    )


def _render_workspace() -> dict[str, object] | None:
    with st.container(border=True):
        st.markdown(
            '<div class="workspace-title">Create highlights</div>'
            '<div class="workspace-note">Choose a source, tune the clip settings, '
            'and run every model locally.</div>',
            unsafe_allow_html=True,
        )
        with st.container():
            st.subheader("Video source")
            source_mode = st.radio(
                "Source type",
                ["Upload video", "Video URL"],
                horizontal=True,
                key="source_mode",
            )
            uploaded = None
            url = ""
            use_browser_cookies = False
            cookie_browser = None
            cookie_file = None
            if source_mode == "Upload video":
                uploaded = st.file_uploader(
                    "Choose a video",
                    type=["mp4", "mov", "mkv", "webm", "avi", "mpeg", "mpg"],
                    help="Maximum upload size: 500 MB. The file stays on this machine.",
                )
            else:
                url = st.text_input(
                    "Video URL",
                    placeholder="https://...",
                    help="yt-dlp downloads the source for local processing.",
                )
                use_browser_cookies = st.toggle(
                    "Use local browser cookies",
                    value=False,
                    help="Use a signed-in browser session for YouTube bot checks.",
                )
                cookie_browser = st.selectbox(
                    "Browser",
                    ["auto", "firefox", "brave", "chrome", "chromium"],
                    index=0,
                    disabled=not use_browser_cookies,
                )
                cookie_file = st.file_uploader(
                    "Netscape cookies file",
                    type=["txt"],
                    help="Optional exported YouTube cookies for authenticated links.",
                )

            st.subheader("Clip settings")
            clip_duration = st.number_input(
                "Clip duration (seconds)",
                min_value=30,
                max_value=300,
                value=120,
                step=10,
                help="The duration of every generated clip.",
            )
            clip_count = st.number_input(
                "Amount of clips",
                min_value=1,
                max_value=20,
                value=1,
                step=1,
                help="The tool creates up to this many clips when the video length allows it.",
            )

            with st.expander("Advanced settings", expanded=False):
                chunk_duration = st.slider(
                    "Chunk duration",
                    min_value=300,
                    max_value=600,
                    value=300,
                    step=60,
                    help="The source is divided into 5–10 minute chunks.",
                )
                step = st.slider(
                    "Candidate step",
                    min_value=5,
                    max_value=30,
                    value=10,
                    step=5,
                    help="Smaller steps find more precise moments but take longer.",
                )

            with st.expander("Local AI models", expanded=False):
                semantic = st.toggle(
                    "Semantic analysis",
                    value=False,
                    help="Whisper, CLIP, topic relevance, and audio events.",
                )
                semantic_topic = st.text_input(
                    "Topic",
                    placeholder="e.g. product launch",
                    help="Used to rank spoken moments by topic relevance.",
                )
                semantic_concepts = st.text_area(
                    "Visual concepts",
                    value=", ".join(DEFAULT_CONCEPTS),
                    height=110,
                )
                semantic_weight = st.slider(
                    "Semantic influence",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.65,
                    step=0.05,
                )
                device = st.selectbox(
                    "Compute device",
                    ["auto", "cpu", "cuda"],
                    index=0,
                )

                face = st.toggle(
                    "Face identification",
                    value=False,
                    help="MTCNN + local face embeddings.",
                )
                target_person = st.text_input("Target person", placeholder="Alice")
                face_files = st.file_uploader(
                    "Face reference images",
                    type=["jpg", "jpeg", "png", "webp"],
                    accept_multiple_files=True,
                    help="Upload reference photos for the target person.",
                )

                speaker = st.toggle(
                    "Speaker diarization",
                    value=False,
                    help="SpeechBrain speaker embeddings.",
                )
                target_speaker = st.text_input("Target speaker", placeholder="Alice")
                speaker_files = st.file_uploader(
                    "Voice reference recordings",
                    type=["wav", "flac", "ogg"],
                    accept_multiple_files=True,
                    help="Upload reference recordings for the target speaker.",
                )

            submitted = st.button(
                "Create highlights",
                type="primary",
                use_container_width=True,
            )

        if not submitted:
            return None

        if source_mode == "Upload video" and uploaded is None:
            st.error("Choose a video to upload.")
            return None
        if source_mode == "Video URL" and not url.strip():
            st.error("Enter a video URL.")
            return None

        return {
            "source_mode": source_mode,
            "uploaded": uploaded,
            "url": url.strip(),
            "cookie_file": cookie_file,
            "cookie_browser": (
                cookie_browser if use_browser_cookies else None
            ),
            "chunk_duration": chunk_duration,
            "clip_duration": clip_duration,
            "step": step,
            "clip_count": clip_count,
            "semantic": semantic,
            "semantic_topic": semantic_topic.strip() or None,
            "semantic_concepts": [
                value.strip()
                for value in semantic_concepts.split(",")
                if value.strip()
            ],
            "semantic_weight": semantic_weight,
            "device": device,
            "face": face,
            "target_person": target_person.strip() or None,
            "face_files": face_files,
            "speaker": speaker,
            "target_speaker": target_speaker.strip() or None,
            "speaker_files": speaker_files,
        }


def _create_semantic(config: dict[str, object]) -> SemanticScorer | None:
    if not (
        config["semantic"]
        or config["face"]
        or config["speaker"]
    ):
        return None
    return SemanticScorer(
        SemanticConfig(
            device=str(config["device"]),
            semantic_mode=bool(config["semantic"]),
            face_identification=bool(config["face"]),
            face_references=config["face_references"],
            target_person=config["target_person"],
            speaker_diarization=bool(config["speaker"]),
            speaker_references=config["speaker_references"],
            target_speaker=config["target_speaker"],
        )
    )


def _run(config: dict[str, object]) -> None:
    progress_card = st.empty()
    active_step = 0

    def render_progress(message: str, fraction: float) -> None:
        nonlocal active_step
        lowered = message.lower()
        if "analy" in lowered or "ai model" in lowered:
            active_step = 1
        elif "rank" in lowered:
            active_step = 2
        elif "export" in lowered or "finished" in lowered:
            active_step = 3
        elif "prepare" in lowered or "source ready" in lowered:
            active_step = 0
        progress_card.markdown(
            _progress_markup(message, fraction, active_step),
            unsafe_allow_html=True,
        )

    def update(message: str, fraction: float) -> None:
        render_progress(message, fraction)

    try:
        render_progress("Preparing source...", 0.02)
        if config["source_mode"] == "Upload video":
            source = str(
                _save_uploaded(
                    config["uploaded"],
                    Path(config["uploaded"].name).name,
                )
            )
        else:
            source = str(config["url"])

        face_references = None
        if config["face_files"]:
            face_references = str(
                _save_references(
                    config["face_files"],
                    str(config["target_person"] or ""),
                    "faces",
                )
            )

        speaker_references = None
        if config["speaker_files"]:
            speaker_references = str(
                _save_references(
                    config["speaker_files"],
                    str(config["target_speaker"] or ""),
                    "speakers",
                )
            )

        semantic_config = dict(config)
        semantic_config["face_references"] = face_references
        semantic_config["speaker_references"] = speaker_references
        semantic = _create_semantic(semantic_config)

        cookie_file = None
        if config["cookie_file"]:
            cookie_file = _workspace() / "cookies" / "cookies.txt"
            cookie_file.parent.mkdir(parents=True, exist_ok=True)
            cookie_file.write_bytes(config["cookie_file"].getvalue())

        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        output_dir = _workspace() / "output" / run_name
        results = process_video(
            source,
            output_dir,
            model_path=default_model_path(),
            chunk_duration=int(config["chunk_duration"]),
            clip_duration=int(config["clip_duration"]),
            step=int(config["step"]),
            clips_per_chunk=20,
            max_clips=int(config["clip_count"]),
            semantic=semantic,
            semantic_concepts=list(config["semantic_concepts"]),
            semantic_topic=config["semantic_topic"],
            semantic_weight=float(config["semantic_weight"]),
            progress_callback=update,
            cookie_file=str(cookie_file) if cookie_file else None,
            cookie_browser=config["cookie_browser"],
        )

        manifest_path = output_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        st.session_state.results = results
        st.session_state.manifest = manifest
        st.session_state.output_dir = output_dir
        st.session_state.source = source
        st.session_state.run_error = None
        render_progress(
            f"Finished · created {len(results)} highlight(s)",
            1.0,
        )
    except (VideoError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        progress_card.markdown(
            _progress_markup("Processing failed", 0.0, active_step),
            unsafe_allow_html=True,
        )
        st.session_state.run_error = str(exc)
        st.error(str(exc))


def _render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Local AI video workspace</div>
            <div class="hero-title">Find the moments worth sharing.</div>
            <p>Upload a video or paste a link. AutoClipper divides it into
            manageable chunks, ranks the strongest moments, and exports
            high-resolution clips—all on your machine.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_empty_state() -> None:
    columns = st.columns(3)
    columns[0].markdown(
        '<div class="card"><div class="card-title">1. Add a video</div>'
        '<div class="card-meta">Upload a file or paste a supported link.</div></div>',
        unsafe_allow_html=True,
    )
    columns[1].markdown(
        '<div class="card"><div class="card-title">2. Choose a signal</div>'
        '<div class="card-meta">Use activity, topics, faces, speakers, or all.</div></div>',
        unsafe_allow_html=True,
    )
    columns[2].markdown(
        '<div class="card"><div class="card-title">3. Export clips</div>'
        '<div class="card-meta">Download ready-to-share MP4 highlights.</div></div>',
        unsafe_allow_html=True,
    )


def _render_results() -> None:
    results = st.session_state.get("results", [])
    manifest = st.session_state.get("manifest")
    if not results or manifest is None:
        return

    st.markdown("## Highlights")
    metrics = st.columns(3)
    metrics[0].metric("Clips created", len(results))
    metrics[1].metric(
        "Source duration",
        _format_seconds(float(manifest.get("duration_seconds", 0))),
    )
    metrics[2].metric(
        "Average score",
        f"{sum(result.score for result in results) / len(results):.2f}",
    )

    manifest_path = Path(st.session_state.output_dir) / "manifest.json"
    st.download_button(
        "Download manifest",
        manifest_path.read_bytes(),
        file_name="manifest.json",
        mime="application/json",
        use_container_width=False,
    )

    for index, result in enumerate(results, start=1):
        with st.container(border=True):
            st.markdown(
                f"### Highlight {index} · {_format_seconds(result.start)}–"
                f"{_format_seconds(result.end)}"
            )
            st.caption(
                f"Chunk {result.chunk_index + 1} · score {result.score:.3f}"
            )
            st.video(str(result.path))
            st.download_button(
                "Download MP4",
                result.path.read_bytes(),
                file_name=result.path.name,
                mime="video/mp4",
                key=f"download_{index}",
                use_container_width=True,
            )

    evidence = manifest.get("semantic_evidence", [])
    if evidence:
        with st.expander("Semantic evidence", expanded=False):
            for chunk in evidence:
                st.markdown(f"**Chunk {chunk['chunk_index'] + 1}**")
                if chunk.get("transcript"):
                    st.write(chunk["transcript"])
                st.json(
                    {
                        "visual_concepts": chunk.get("visual_concepts", []),
                        "audio_events": chunk.get("audio_events", []),
                        "faces": chunk.get("faces", []),
                        "speakers": chunk.get("speakers", []),
                    }
                )


def run() -> None:
    st.set_page_config(
        page_title="AutoClipper",
        page_icon="AC",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_css()
    st.markdown(
        '<div class="brand"><span class="brand-mark">AC</span> AutoClipper</div>',
        unsafe_allow_html=True,
    )
    _render_hero()
    config = _render_workspace()

    if config is not None:
        st.session_state.results = []
        st.session_state.manifest = None
        _run(config)

    if st.session_state.get("results"):
        _render_results()
    else:
        _render_empty_state()


if __name__ == "__main__":
    run()
