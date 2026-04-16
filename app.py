"""
app.py — Streamlit frontend for Voice-Controlled Local AI Agent

Pipeline: Audio Input → Whisper STT → Ollama Intent → Tool Execution → UI
"""

import io
import sys
import logging
from pathlib import Path
from typing import Optional

import streamlit as st

# ── Page config (MUST be the very first Streamlit call) ───────────────────────
st.set_page_config(
    page_title="VoiceAgent | Local AI",
    page_icon="mic",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.append(str(Path(__file__).parent))
logging.basicConfig(level=logging.WARNING)

from agent.intent.classifier import IntentClassifier, IntentResult
from agent.executor import Executor
from agent.memory import SessionMemory
from agent.llm.ollama_client import OllamaClient
from agent.tools.file_ops import list_output_files
from config import OLLAMA_MODEL, STT_MODEL_ID, OUTPUT_DIR, DEVICE

# ── Constants ─────────────────────────────────────────────────────────────────
FILE_WRITING_INTENTS = {"create_file", "write_code", "move_file"}

INTENT_META = {
    "create_file":  {"icon": "+", "label": "Create File",  "color": "#3b82f6"},
    "move_file":    {"icon": ">", "label": "Move File",    "color": "#f97316"},
    "write_code":   {"icon": "<>", "label": "Write Code",   "color": "#a855f7"},
    "summarize":    {"icon": "T", "label": "Summarize",    "color": "#10b981"},
    "general_chat": {"icon": "Q", "label": "General Chat", "color": "#f59e0b"},
}


# ══════════════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════════════

def inject_css() -> None:
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Background ── */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #0d1117 60%, #0a0f1e 100%);
    }
    .block-container { padding-top: 1.5rem; max-width: 1200px; }

    /* ── Hero ── */
    .hero { text-align: center; padding: 2.5rem 0 1rem; }
    .hero h1 {
        font-size: 3.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #c084fc 0%, #818cf8 50%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -0.03em;
        margin-bottom: 0.4rem;
        line-height: 1.1;
    }
    .hero p { color: #64748b; font-size: 1rem; margin: 0; }

    /* ── Pipeline step header ── */
    .step-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.85rem;
    }
    .step-number {
        background: linear-gradient(135deg, #a855f7, #3b82f6);
        color: white;
        border-radius: 50%;
        width: 30px; height: 30px;
        display: flex; align-items: center; justify-content: center;
        font-weight: 700; font-size: 0.82rem;
        flex-shrink: 0;
    }
    .step-title { font-size: 1.15rem; font-weight: 600; color: #e2e8f0; }

    /* ── Transcription bubble ── */
    .transcription-bubble {
        background: rgba(56, 189, 248, 0.07);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 1rem 1.4rem;
        font-size: 1.05rem;
        color: #e2e8f0;
        font-style: italic;
        line-height: 1.65;
    }

    /* ── Intent badges ── */
    .intent-badges { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.4rem 0 0.9rem; }
    .intent-badge {
        display: inline-flex; align-items: center; gap: 0.4rem;
        padding: 0.38rem 0.85rem;
        border-radius: 50px;
        font-weight: 600; font-size: 0.82rem;
        border: 1px solid;
    }

    /* ── Summary card ── */
    .summary-card {
        background: rgba(16, 185, 129, 0.06);
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 14px;
        padding: 1rem 1.4rem;
        color: #e2e8f0;
        line-height: 1.7;
    }

    /* ── Status dots ── */
    .status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 5px; }
    .dot-green { background: #10b981; box-shadow: 0 0 8px #10b98180; }
    .dot-red   { background: #ef4444; box-shadow: 0 0 8px #ef444480; }
    .dot-blue  { background: #3b82f6; box-shadow: 0 0 8px #3b82f680; }
    .dot-gray  { background: #6b7280; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: rgba(8, 8, 20, 0.97);
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    /* ── Primary button ── */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #a855f7, #3b82f6) !important;
        border: none !important;
        color: white !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.5rem !important;
        border-radius: 10px !important;
        font-size: 0.95rem !important;
        transition: opacity 0.2s, transform 0.1s !important;
    }
    .stButton > button[kind="primary"]:hover { opacity: 0.85 !important; transform: translateY(-1px) !important; }

    /* ── Secondary button ── */
    .stButton > button[kind="secondary"] {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        color: #cbd5e1 !important;
        border-radius: 10px !important;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255,255,255,0.03);
        border-radius: 10px;
        padding: 0.2rem;
        gap: 0.2rem;
    }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; font-weight: 500; }

    /* ── Divider ── */
    hr { border: none; border-top: 1px solid rgba(255,255,255,0.07); margin: 1.25rem 0; }

    /* ── Empty state ── */
    .empty-state {
        text-align: center;
        padding: 3.5rem 1rem;
        color: #475569;
    }
    .empty-state .emoji { font-size: 3rem; margin-bottom: 0.75rem; }
    .empty-state p { font-size: 1rem; margin: 0; }

    .stStatus { border-radius: 12px !important; }
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Cached resource loaders  (shared for entire Streamlit session)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading Whisper STT model + warming up CUDA -- first run only...")
def load_transcriber():
    """
    Import and eagerly load the Transcriber with warmup so the first
    recording is fast. The loading spinner runs only once (cached).
    """
    try:
        from agent.stt.transcriber import Transcriber  # noqa: PLC0415
        transcriber = Transcriber(eager_load=True)
        return transcriber
    except ImportError as exc:
        st.error(
            f"**STT model unavailable:** {exc}\n\n"
            "Install with: `pip install transformers accelerate torch torchaudio`"
        )
        return None


@st.cache_resource(show_spinner=False)
def load_ollama_client() -> OllamaClient:
    return OllamaClient()


@st.cache_resource(show_spinner=False)
def load_classifier() -> IntentClassifier:
    return IntentClassifier(client=load_ollama_client())


# ══════════════════════════════════════════════════════════════════════════════
# Session state init
# ══════════════════════════════════════════════════════════════════════════════

def init_state() -> None:
    defaults: dict = {
        "memory":           SessionMemory(),
        "stage":            "idle",   # idle | confirming | done
        "transcription":    None,
        "intent_result":    None,
        "tool_results":     None,
        "confirm_message":  None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> None:
    with st.sidebar:
        # Branding
        st.markdown("""
        <div style="text-align:center; padding:1.2rem 0 0.5rem;">
            <div style="font-size:2.5rem">MIC</div>
            <h2 style="margin:0.25rem 0 0; font-weight:800;
                background:linear-gradient(135deg,#c084fc,#38bdf8);
                -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                VoiceAgent
            </h2>
            <p style="color:#475569; font-size:0.78rem; margin:0.2rem 0 0;">
                Local AI · 100% On-Device
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # ── System status ────────────────────────────────────────────────────
        st.markdown("**System Status**")

        client   = load_ollama_client()
        ollama_ok = client.is_available()

        ollama_dot = "dot-green" if ollama_ok else "dot-red"
        gpu_dot    = "dot-blue"  if DEVICE == "cuda" else "dot-gray"
        ollama_txt = f"✓ {OLLAMA_MODEL}" if ollama_ok else "✗ Offline"
        device_txt = "GPU (CUDA)" if DEVICE == "cuda" else "CPU"

        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07);
                    border-radius:10px; padding:0.75rem 0.9rem; margin-bottom:0.5rem;">
            <div style="color:#cbd5e1; font-size:0.83rem; margin-bottom:0.3rem;">
                <span class="status-dot {ollama_dot}"></span>Ollama {ollama_txt}
            </div>
            <div style="color:#cbd5e1; font-size:0.83rem;">
                <span class="status-dot {gpu_dot}"></span>{device_txt}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if not ollama_ok:
            st.caption("Tip: Start with: `ollama serve`")

        st.caption(f"STT model: `{STT_MODEL_ID.split('/')[-1]}`")

        st.divider()

        # ── Session stats ────────────────────────────────────────────────────
        mem = st.session_state.memory
        c1, c2 = st.columns(2)
        c1.metric("Actions", mem.action_count)
        c2.metric("Chat Turns", mem.turn_count)

        if st.button("New Session", use_container_width=True):
            mem.clear_all()
            st.session_state.update({
                "stage": "idle", "transcription": None,
                "intent_result": None, "tool_results": None,
                "confirm_message": None,
            })
            st.rerun()

        st.divider()

        # ── Session log ──────────────────────────────────────────────────────
        st.markdown("**Session Log**")
        actions = mem.get_actions()
        if not actions:
            st.caption("No actions recorded yet.")
        else:
            for action in reversed(actions[-8:]):
                icon  = "[OK]" if action.success else "[FAIL]"
                label = INTENT_META.get(action.intent, {}).get("label", action.intent)
                with st.expander(f"{icon} {action.timestamp} · {label}"):
                    st.caption(f"**Said:** _{action.transcription}_")
                    st.caption(f"**Action:** {action.action}")
                    if action.output_preview:
                        st.code(action.output_preview, language=None)

        st.divider()

        # ── Output files ─────────────────────────────────────────────────────
        st.markdown("**Output Files**")
        files = list_output_files()
        if not files:
            st.caption("No files created yet.")
        else:
            for f in files:
                fp   = Path(OUTPUT_DIR) / f
                size = fp.stat().st_size if fp.exists() else 0
                st.caption(f"`{f}` — {size:,} bytes")


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline helpers
# ══════════════════════════════════════════════════════════════════════════════

def do_transcribe(audio_bytes: bytes, suffix: str) -> Optional[str]:
    """Run Whisper STT. Returns text or None on failure."""
    transcriber = load_transcriber()
    if transcriber is None:
        st.error(
            "**Transcriber not available.** "
            "Install missing packages: `pip install transformers accelerate`"
        )
        return None
    result = transcriber.transcribe_bytes(audio_bytes, suffix=suffix)
    if not result.success:
        st.error(f"Transcription failed: {result.warning}")
        return None
    return result.text


def do_classify(text: str) -> IntentResult:
    """Run intent classification. Always returns an IntentResult (may be fallback)."""
    history = st.session_state.memory.get_history()
    result  = load_classifier().classify(text, history=history)
    return result


def do_execute(intent_result: IntentResult, transcription: str) -> list:
    """Run executor without confirmation callback (used after user confirms)."""
    executor = Executor(
        client           = load_ollama_client(),
        memory           = st.session_state.memory,
        confirm_callback = None,   # bypass — user already confirmed in UI
    )
    return executor.run(intent_result, transcription)


# ══════════════════════════════════════════════════════════════════════════════
# Results renderer
# ══════════════════════════════════════════════════════════════════════════════

def _step_header(number: str, icon: str, title: str) -> None:
    st.markdown(f"""
    <div class="step-header">
        <div class="step-number">{number}</div>
        <div class="step-title">{icon} {title}</div>
    </div>
    """, unsafe_allow_html=True)


def render_results() -> None:
    transcription = st.session_state.transcription
    intent_result = st.session_state.intent_result
    tool_results  = st.session_state.tool_results

    if not transcription:
        return

    st.markdown("---")
    st.markdown("## Pipeline Results")

    # ── Step 1: Transcription ─────────────────────────────────────────────────
    _step_header("1", "", "Transcription")
    st.markdown(f"""
    <div class="transcription-bubble">"{transcription}"</div>
    """, unsafe_allow_html=True)

    if not intent_result:
        return

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Step 2: Intent ────────────────────────────────────────────────────────
    _step_header("2", "", "Detected Intent")

    badges = ""
    for intent in intent_result.intents:
        m = INTENT_META.get(intent, {"icon": "*", "label": intent, "color": "#6b7280"})
        c = m["color"]
        badges += (
            f'<span class="intent-badge" '
            f'style="color:{c}; border-color:{c}50; background:{c}18;">'
            f'{m["icon"]} {m["label"]}</span>'
        )
    st.markdown(f'<div class="intent-badges">{badges}</div>', unsafe_allow_html=True)

    if intent_result.entities:
        with st.expander("Extracted Entities", expanded=True):
            cols = st.columns(min(len(intent_result.entities), 3))
            for i, (k, v) in enumerate(intent_result.entities.items()):
                with cols[i % len(cols)]:
                    st.metric(k, str(v))

    if intent_result.warning:
        st.warning(f"{intent_result.warning}")

    if not tool_results:
        return

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Step 3: Tool results ──────────────────────────────────────────────────
    for idx, result in enumerate(tool_results):
        suffix = f" ({idx + 1})" if len(tool_results) > 1 else ""
        _step_header("3", "", f"Tool Result{suffix}")

        if result.success:
            st.success(f"{result.message}")
        else:
            st.error(f"{result.message}")

        if result.output:
            intent = (
                intent_result.intents[idx]
                if idx < len(intent_result.intents)
                else intent_result.primary_intent
            )

            if intent == "write_code":
                lang = intent_result.entities.get("language", "python")
                st.code(result.output, language=lang)

            elif intent == "general_chat":
                st.markdown(result.output)

            else:
                safe = result.output.replace("<", "&lt;").replace(">", "&gt;")
                safe = safe.replace("\n", "<br>")
                st.markdown(
                    f'<div class="summary-card">{safe}</div>',
                    unsafe_allow_html=True,
                )

        if result.filepath:
            st.caption(f"Saved to: `{result.filepath}`")


# ══════════════════════════════════════════════════════════════════════════════
# Main app
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    inject_css()
    init_state()
    render_sidebar()

    # ── Hero ──────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero">
        <h1>VoiceAgent</h1>
        <p>Voice-controlled local AI · Whisper STT + Ollama LLM · 100% on-device</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Audio input ───────────────────────────────────────────────────────────
    st.markdown("### Audio Input")

    tab_upload, tab_mic = st.tabs(["Upload File", "Microphone"])

    audio_bytes: Optional[bytes] = None
    audio_suffix = ".wav"

    with tab_upload:
        uploaded = st.file_uploader(
            "Drop your audio file here",
            type=["wav", "mp3", "m4a", "ogg", "flac", "webm"],
            label_visibility="collapsed",
        )
        if uploaded:
            audio_bytes  = uploaded.read()
            audio_suffix = Path(uploaded.name).suffix or ".wav"
            st.audio(audio_bytes, format=f"audio/{audio_suffix.lstrip('.')}")
            st.success(f"Loaded: `{uploaded.name}`")

    with tab_mic:
        mic_audio = st.audio_input("Record a voice message", key="mic_rec")
        if mic_audio is not None:
            audio_bytes  = mic_audio.read()
            audio_suffix = ".wav"
            st.audio(audio_bytes, format="audio/wav")
            st.success("Recording ready -- click **Process Audio** below.")

    # ── Human-in-the-loop confirmation ───────────────────────────────────────
    if st.session_state.stage == "confirming":
        st.markdown("---")
        st.markdown("### Confirm File Operation")
        st.warning(
            f"**{st.session_state.confirm_message}**\n\n"
            "This will write to your local filesystem."
        )

        col_yes, col_no, _ = st.columns([1, 1, 2])
        with col_yes:
            if st.button("Confirm & Execute", type="primary", use_container_width=True):
                with st.spinner("Executing…"):
                    results = do_execute(
                        st.session_state.intent_result,
                        st.session_state.transcription,
                    )
                st.session_state.tool_results  = results
                st.session_state.stage         = "done"
                st.session_state.confirm_message = None
                st.rerun()
        with col_no:
            if st.button("Cancel", use_container_width=True):
                st.session_state.stage          = "idle"
                st.session_state.confirm_message = None
                st.info("Action cancelled.")
                st.rerun()

        # Show transcription + intent above the confirmation prompt
        render_results()
        return

    # ── Process button ────────────────────────────────────────────────────────
    st.markdown("")
    col_btn, _ = st.columns([1, 4])
    with col_btn:
        process_clicked = st.button(
            "Process Audio",
            type="primary",
            disabled=(audio_bytes is None),
            use_container_width=True,
        )

    if not audio_bytes and st.session_state.stage == "idle":
        st.markdown("""
        <div class="empty-state">
            <div class="emoji">MIC</div>
            <p>Upload an audio file or record via microphone, then click <strong>Process Audio</strong></p>
        </div>
        """, unsafe_allow_html=True)

    # ── Pipeline execution ────────────────────────────────────────────────────
    if process_clicked and audio_bytes:
        # Reset previous run
        st.session_state.update({
            "stage": "idle", "transcription": None,
            "intent_result": None, "tool_results": None,
            "confirm_message": None,
        })

        # Step 1 — Transcribe
        with st.status("Transcribing audio...", expanded=True) as status:
            text = do_transcribe(audio_bytes, audio_suffix)
            if text is None:
                status.update(label="Transcription failed", state="error")
                st.stop()
            st.session_state.transcription = text
            preview = text[:70] + ("…" if len(text) > 70 else "")
            status.update(label=f'"{preview}"', state="complete")

        # Step 2 — Classify intent
        with st.status("Classifying intent...", expanded=True) as status:
            intent_result = do_classify(text)
            st.session_state.intent_result = intent_result
            label = " + ".join(intent_result.intents)
            status.update(label=f"Intent: {label}", state="complete")

        # Step 3 — Check if confirmation needed (human-in-the-loop)
        needs_confirm = any(i in FILE_WRITING_INTENTS for i in intent_result.intents)

        if needs_confirm:
            filename = intent_result.entities.get("filename", "a new file")
            st.session_state.stage          = "confirming"
            st.session_state.confirm_message = (
                f"This will create/write to `output/{filename}`. Proceed?"
            )
            st.rerun()
        else:
            # Execute immediately (chat / summarize — no disk writes)
            with st.status("Executing action...", expanded=True) as status:
                results = do_execute(intent_result, text)
                st.session_state.tool_results = results
                status.update(label="Done!", state="complete")

            st.session_state.stage = "done"
            st.rerun()

    # ── Show final results ────────────────────────────────────────────────────
    if st.session_state.stage == "done":
        render_results()


if __name__ == "__main__":
    main()
