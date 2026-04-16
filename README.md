# VoiceAgent — Local Voice-Controlled AI Agent

A fully **local, privacy-first** voice AI agent that converts spoken commands into real actions on your machine. The system transcribes speech with **Whisper large-v3**, classifies intent with a local **Ollama LLM**, and executes tool actions — all through an interactive **Streamlit UI**, entirely on-device with zero cloud dependencies.

> **No API keys. No cloud. No data leaves your machine.**

---

## Table of Contents

- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Configuration](#configuration)
- [Usage](#usage)
- [Supported Intents](#supported-intents)
- [Pipeline Walkthrough](#pipeline-walkthrough)
- [Design Decisions](#design-decisions)
- [Testing](#testing)
- [Hardware Compatibility](#hardware-compatibility)
- [Security & Sandboxing](#security--sandboxing)
- [Future Scope](#future-scope)
- [Dependencies](#dependencies)
- [License](#license)

---

## Key Features

| Feature | Description |
|---|---|
| **Speech-to-Text** | HuggingFace Whisper large-v3 via `transformers` pipeline — GPU-accelerated, local inference |
| **Intent Classification** | Local Ollama LLM (llama3) with structured JSON output and few-shot prompting |
| **Tool Execution Engine** | Modular tool dispatch — file creation, code generation, text summarization, file operations, general chat |
| **Compound Commands** | Multi-intent parsing in a single utterance: *"Summarize this and save it to summary.txt"* |
| **Human-in-the-Loop** | Confirmation dialog before any filesystem write operation |
| **Session Memory** | LLM conversation history (configurable depth) + action log across turns |
| **Graceful Degradation** | Handles silent audio, unintelligible speech, offline Ollama, and unknown intents with clear user feedback |
| **Safety Sandbox** | All file I/O restricted to `output/` — path traversal attempts are detected and blocked |
| **Streamlit UI** | Step-by-step pipeline visualization with live status, session log, and output file browser |

---

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Frontend** | Streamlit 1.56+ | Interactive web UI with real-time pipeline feedback |
| **Speech-to-Text** | HuggingFace `transformers` + Whisper large-v3 | Local, GPU-accelerated speech recognition |
| **LLM Backend** | Ollama (llama3) | Local intent classification, code generation, summarization, chat |
| **Audio Processing** | `soundfile`, `numpy`, `torchaudio` | Audio loading, resampling, format conversion |
| **ML Framework** | PyTorch (CUDA 12.x) | GPU inference for Whisper and Ollama |
| **Language** | Python 3.10+ | Core application logic |

---

## System Architecture

The agent follows a **pipeline architecture** with four sequential stages, each implemented as an independent, testable module:

```
                            ┌─────────────────────────────────────┐
                            │         Streamlit UI (app.py)       │
                            │                                     │
                            │  ┌─────────┐  ┌──────┐  ┌───────┐  │
                            │  │  Audio  │  │Result│  │Sidebar│  │
                            │  │  Input  │  │Panel │  │  Log  │  │
                            │  └────┬────┘  └──────┘  └───────┘  │
                            └───────┼─────────────────────────────┘
                                    │ audio bytes
                                    ▼
                    ┌───────────────────────────────────┐
                    │  Stage 1: Speech-to-Text (STT)    │
                    │  agent/stt/transcriber.py          │
                    │  Whisper large-v3 (HuggingFace)    │
                    │  GPU: ~6GB VRAM, ~2-4s latency     │
                    └───────────────┬───────────────────┘
                                    │ transcribed text
                                    ▼
                    ┌───────────────────────────────────┐
                    │  Stage 2: Intent Classification    │
                    │  agent/intent/classifier.py        │
                    │  Ollama llama3 (JSON mode)          │
                    │  Few-shot prompted, temp=0.1        │
                    └───────────────┬───────────────────┘
                                    │ IntentResult (intents + entities)
                                    ▼
                    ┌───────────────────────────────────┐
                    │  Stage 3: Human-in-the-Loop       │
                    │  (for file-writing intents only)   │
                    │  UI confirmation dialog             │
                    └───────────────┬───────────────────┘
                                    │ confirmed
                                    ▼
                    ┌───────────────────────────────────┐
                    │  Stage 4: Tool Execution           │
                    │  agent/executor.py                  │
                    │  Routes to: file_ops, code_gen,     │
                    │  summarizer, ollama_client (chat)    │
                    └───────────────┬───────────────────┘
                                    │
                         ┌──────────┼──────────┐
                         ▼          ▼          ▼
                    ┌─────────┐ ┌────────┐ ┌──────────┐
                    │file_ops │ │code_gen│ │summarizer│
                    │move_file│ │        │ │          │
                    └────┬────┘ └───┬────┘ └────┬─────┘
                         │         │           │
                         ▼         ▼           ▼
                    ┌──────────────────────────────────┐
                    │         output/ (sandboxed)       │
                    └──────────────────────────────────┘
```

### Data Flow

1. **Audio Input** — User uploads a file or records via browser microphone (`st.audio_input`)
2. **STT** — Whisper large-v3 transcribes audio to text with silence/noise detection
3. **Classification** — Ollama llama3 parses transcription into structured `IntentResult` (intents + entities) via JSON-mode prompting
4. **Confirmation** — File-writing intents trigger a UI confirmation before execution
5. **Execution** — `Executor` dispatches to the appropriate tool based on classified intent
6. **Memory** — Results are logged to `SessionMemory` for multi-turn context and UI display

---

## Project Structure

```
mem0_agent/
├── app.py                          # Streamlit UI — entry point
├── config.py                       # Centralized configuration (models, paths, intents)
├── requirements.txt                # Python dependencies
├── README.md
│
├── agent/                          # Core agent modules
│   ├── executor.py                 # Intent-to-tool dispatcher + human-in-the-loop
│   ├── memory.py                   # Session memory (LLM history + action log)
│   │
│   ├── stt/
│   │   └── transcriber.py          # Whisper large-v3 STT pipeline
│   │
│   ├── llm/
│   │   └── ollama_client.py        # Ollama REST API wrapper (chat + completion + JSON)
│   │
│   ├── intent/
│   │   └── classifier.py           # LLM-based intent classification + entity extraction
│   │
│   └── tools/
│       ├── file_ops.py             # Safe file/folder create, move, rename (sandboxed)
│       ├── code_gen.py             # LLM-powered code generation + file save
│       └── summarizer.py           # LLM-powered text summarization
│
├── output/                         # Sandboxed output directory (all writes go here)
│
└── tests/
    ├── test_stt.py                 # STT module tests (file + synthetic audio)
    ├── test_intent.py              # Intent classifier accuracy tests
    └── test_tools.py               # End-to-end tool execution tests
```

---

## Prerequisites

| Requirement | Details |
|---|---|
| **Python** | 3.10 or 3.11 |
| **Ollama** | [ollama.com/download](https://ollama.com/download) — local LLM server |
| **GPU (recommended)** | NVIDIA GPU with >= 6 GB VRAM (RTX 4060/4070+) |
| **CUDA** | 12.x (for GPU acceleration) |
| **RAM** | >= 16 GB |
| **Disk** | >= 6 GB free (Whisper model weights are downloaded on first run) |

> **No GPU?** The system auto-detects and falls back to CPU. STT will be slower (~15-40s per clip) but fully functional.

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/IammSwanand/mem0_agent.git
cd mem0_agent
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

> **Windows + NVIDIA GPU**: If `torch` installs a CPU-only build, reinstall with CUDA support:
> ```bash
> pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
> ```

### 4. Install and Start Ollama

```bash
# Download from https://ollama.com/download, then:
ollama pull llama3
ollama serve
```

This starts the local LLM server on `http://localhost:11434`.

### 5. Launch the Application

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. The Whisper model will be downloaded automatically on the first run (~3 GB).

---

## Configuration

All settings are centralized in [`config.py`](config.py):

```python
# Speech-to-Text
STT_MODEL_ID = "openai/whisper-large-v3"     # Downgrade to "openai/whisper-medium" if VRAM < 6GB
STT_LANGUAGE = "english"                      # Set to None for auto-detection

# LLM / Intent Classification
OLLAMA_MODEL    = "llama3"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TIMEOUT  = 60                          # seconds

# Session Memory
MAX_HISTORY = 6                               # number of past turns kept in LLM context

# Safety
OUTPUT_DIR = "./output"                       # all file operations sandboxed here
```

---

## Usage

1. **Start Ollama** in a separate terminal: `ollama serve`
2. **Launch the app**: `streamlit run app.py`
3. **Provide audio input** — either upload a file (WAV, MP3, M4A, OGG, FLAC, WebM) or record via browser microphone
4. **Click "Process Audio"** — the pipeline runs: transcription -> intent classification -> execution
5. **Confirm file operations** — any write action shows a confirmation dialog before proceeding
6. **View results** — generated code, summaries, and chat responses are displayed inline with file paths

---

## Supported Intents

| Intent | Example Voice Commands |
|---|---|
| `create_file` | *"Create a file called notes.txt"*, *"Make a folder called projects"* |
| `move_file` | *"Move quicksort.py into the python folder"*, *"Rename notes.txt to meeting_notes.txt"* |
| `write_code` | *"Write a Python retry function"*, *"Generate a JavaScript fetch wrapper and save it to api.js"* |
| `summarize` | *"Summarize this text: ..."*, *"Summarize this and save it to summary.txt"* (compound) |
| `general_chat` | *"What's the difference between async and sync?"*, *"Explain recursion"* |

### Compound Commands

The classifier supports multi-intent commands in a single utterance:

- *"Summarize this and save it to summary.txt"* → `[summarize, create_file]`
- *"Write a Python sort function and create a folder called algorithms"* → `[write_code, create_file]`

---

## Pipeline Walkthrough

**User says:** *"Write a Python retry function and save it to retry.py"*

```
Step 1 — STT
  Whisper large-v3 transcribes: "Write a Python retry function and save it to retry.py"

Step 2 — Intent Classification
  Ollama llama3 returns:
    {
      "intents": ["write_code"],
      "entities": {
        "filename": "retry.py",
        "language": "python",
        "description": "a retry function"
      }
    }

Step 3 — Human-in-the-Loop
  UI shows: "This will create/write to output/retry.py. Proceed?" [Confirm] [Cancel]

Step 4 — Tool Execution
  code_gen calls Ollama -> generates Python code -> saves to output/retry.py

Step 5 — Result Display
  UI displays: generated code with syntax highlighting + saved file path
```

---

## Design Decisions

| Decision | Rationale |
|---|---|
| **Local-only inference** | Privacy-first approach — no data leaves the device. Suitable for sensitive enterprise and personal use cases. |
| **Whisper large-v3 over API** | Eliminates network latency and API costs. Fits in 6GB VRAM on consumer GPUs. |
| **Ollama for LLM** | Provides a production-quality local LLM server with hot-swappable models (llama3, mistral, etc.) |
| **JSON-mode classification** | Low-temperature (0.1) structured output with few-shot prompting ensures reliable, parseable intent extraction |
| **Modular tool system** | Each tool (`file_ops`, `code_gen`, `summarizer`) is independent and testable in isolation |
| **Sandbox-first file I/O** | All writes restricted to `output/` with path traversal detection — prevents accidental or malicious system modifications |
| **Human-in-the-loop** | Mandatory confirmation for any filesystem mutation — critical for trust in voice-controlled systems |
| **Session memory** | Configurable conversation history depth enables multi-turn chat without unbounded context growth |
| **Graceful degradation** | Silent audio, offline services, and parse failures all produce clear, actionable user feedback instead of crashes |

---

## Testing

```bash
# Test STT pipeline (requires GPU / CPU fallback)
python tests/test_stt.py

# Test intent classifier (requires Ollama running)
python tests/test_intent.py

# Test all tools end-to-end (requires Ollama running)
python tests/test_tools.py
```

Each test module can run independently. The intent classifier test validates accuracy across 7 representative inputs covering all supported intents.

---

## Hardware Compatibility

| Configuration | Performance |
|---|---|
| **RTX 4060/4070 (8 GB VRAM)** | Whisper: ~2-4s per 10s clip. Recommended setup. |
| **GPU with < 6 GB VRAM** | Set `STT_MODEL_ID = "openai/whisper-medium"` in config.py (~3 GB VRAM) |
| **CPU Only** | Auto-detected. Whisper: ~15-40s per clip. No config change needed. |
| **API-Based STT (alternative)** | Swap `agent/stt/transcriber.py` internals for a Groq/OpenAI Whisper API call — pipeline is unaffected |

---

## Security & Sandboxing

- **Filesystem sandbox**: All file operations are restricted to the `output/` directory via `_safe_path()` validation
- **Path traversal protection**: Attempts like `../../system.py` are detected and blocked before any I/O occurs
- **Confirmation gates**: Every `create_file`, `write_code`, and `move_file` action requires explicit user confirmation in the UI
- **No network exposure**: The agent makes no external network calls — Ollama and Whisper run entirely on localhost

---

## Future Scope

### 1. Adaptive Learning Loop
Implement a feedback-driven learning mechanism where user corrections (e.g., reclassifying a misidentified intent) are stored and used to fine-tune the classification prompt or model weights over time. This creates a closed-loop system that improves accuracy with continued usage.

### 2. FastAPI Microservice Layer
Expose each agent service as an independent FastAPI endpoint, enabling:
- `POST /stt/transcribe` — standalone speech-to-text
- `POST /intent/classify` — intent classification as a service
- `POST /tools/execute` — tool execution with programmatic control
- `GET /memory/history` — session memory retrieval

This decouples the UI from the backend, enabling integration with third-party clients, mobile apps, CLI tools, and CI/CD pipelines.

### 3. Distributed & Parallel Processing
- **Parallel pipeline stages** — run STT and intent pre-processing concurrently using async workers
- **Distributed model serving** — deploy Whisper and Ollama on separate GPU nodes for horizontal scaling
- **Batch processing** — queue multiple audio inputs and process them in parallel via a task broker (e.g., Celery + Redis)
- **Model sharding** — distribute large model weights across multiple GPUs for faster inference on resource-constrained environments

### 4. Extended Tool Ecosystem
- **Read file / search** — query and read existing files within the sandbox
- **Shell command execution** — controlled subprocess execution with allowlisting
- **Web search integration** — optional online augmentation for general chat
- **Multi-language STT** — leverage Whisper's multilingual capabilities for non-English input

### 5. Persistent Memory & Knowledge Base
- **Cross-session persistence** — store action logs and conversation history in a local database (SQLite / ChromaDB)
- **RAG-augmented chat** — use vector embeddings of past interactions to inform future responses
- **User preference learning** — adapt output format, verbosity, and tool behavior based on historical patterns

---

## Dependencies

| Package | Purpose |
|---|---|
| `transformers` | HuggingFace Whisper pipeline |
| `torch`, `torchaudio` | PyTorch GPU inference |
| `accelerate` | HuggingFace model loading optimization |
| `soundfile`, `numpy` | Audio I/O and processing |
| `streamlit` | Web UI framework |
| `ollama` | Official Ollama Python client |
| `requests` | Ollama REST API communication |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
