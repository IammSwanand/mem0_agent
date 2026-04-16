# VoiceAgent — Local Voice-Controlled AI Agent

A fully **local, offline** voice AI agent that accepts audio input, transcribes speech with **Whisper large-v3**, classifies intent with a local **Ollama LLM**, and executes real actions on your machine — all through a clean **Streamlit UI**.

> **No API keys. No cloud. Everything runs on your hardware.**

---

## Demo

> *See the agent in action: transcribing speech, detecting intent, generating code, and saving files — entirely offline.*

---

## Features

| Feature | Details |
|---|---|
| **Speech-to-Text** | HuggingFace Whisper large-v3 via `transformers` pipeline |
| **Intent Classification** | Local Ollama LLM (llama3) returns structured JSON |
| **Tool Execution** | File creation, code generation, text summarization, chat |
| **Streamlit UI** | Step-by-step pipeline display with live status |
| **Safety Sandbox** | All file operations restricted to `output/` directory |
| **Human-in-the-Loop** | Confirmation dialog before any file write |
| **Compound Commands** | "Summarize this and save it to summary.txt" |
| **Session Memory** | LLM conversation history + action log across turns |
| **Graceful Degradation** | Clear errors for silent audio, offline Ollama, bad intents |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Streamlit UI (app.py)                  │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────────┐  │
│  │  Audio   │   │   Pipeline   │   │   Session Sidebar  │  │
│  │  Input   │   │   Results    │   │  Log + Output Files│  │
│  └──────────┘   └──────────────┘   └────────────────────┘  │
└────────────────────────┬────────────────────────────────────┘
                         │
          ┌──────────────▼──────────────┐
          │     agent/stt/transcriber   │  Whisper large-v3 (GPU)
          │     HuggingFace pipeline    │  → TranscriptionResult
          └──────────────┬──────────────┘
                         │ text
          ┌──────────────▼──────────────┐
          │  agent/intent/classifier    │  Ollama llama3 (JSON mode)
          │     IntentClassifier        │  → IntentResult
          └──────────────┬──────────────┘
                         │ intent + entities
          ┌──────────────▼──────────────┐
          │      agent/executor         │  Routes to correct tool
          │         Executor            │  Human-in-the-loop confirm
          └──────┬──────────────┬───────┘
                 │              │
        ┌────────▼──┐    ┌──────▼────────┐
        │ file_ops  │    │   code_gen    │
        │ summarizer│    │ ollama_client │
        └────────────┘   └───────────────┘
                 │
          ┌──────▼──────┐
          │   output/   │  Sandboxed write directory
          └─────────────┘
```

### Module Map

```
mem0_agent/
├── app.py                      ← Streamlit UI (entry point)
├── config.py                   ← All settings (models, paths, intents)
├── requirements.txt
├── output/                     ← All generated files land here (sandboxed)
├── agent/
│   ├── executor.py             ← Intent → Tool dispatcher
│   ├── memory.py               ← Session memory (LLM history + action log)
│   ├── stt/
│   │   └── transcriber.py      ← Whisper large-v3 STT
│   ├── llm/
│   │   └── ollama_client.py    ← Ollama REST wrapper
│   ├── intent/
│   │   └── classifier.py       ← LLM-based intent + entity extraction
│   └── tools/
│       ├── file_ops.py         ← Safe file/folder creation
│       ├── code_gen.py         ← LLM code generation → file
│       └── summarizer.py       ← LLM text summarization
└── tests/
    ├── test_stt.py
    ├── test_intent.py
    └── test_tools.py
```

---

## System Requirements

| Component | Requirement |
|---|---|
| **OS** | Windows / macOS / Linux |
| **Python** | 3.10 or 3.11 |
| **GPU** | NVIDIA GPU with ≥ 6 GB VRAM (recommended) |
| **Ollama** | [ollama.com/download](https://ollama.com/download) |
| **CUDA** | 12.x (for GPU acceleration) |
| **RAM** | ≥ 16 GB |
| **Disk** | ≥ 6 GB free (for Whisper model weights) |

> **No GPU?** The agent falls back to CPU automatically. STT will be significantly slower (~10–30s per clip). See [Hardware Notes](#hardware-notes) below.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/mem0_agent.git
cd mem0_agent
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows users:** If `torch` installs a CPU-only version, install the CUDA build manually:
> ```bash
> pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
> ```

### 4. Install and start Ollama

```bash
# Download from https://ollama.com/download, then:
ollama pull llama3
ollama serve          # starts the local server on port 11434
```

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Configuration

All settings are in `config.py`:

```python
# STT model — downgrade to "openai/whisper-medium" if VRAM is tight
STT_MODEL_ID = "openai/whisper-large-v3"

# Ollama — make sure the model is pulled: ollama pull llama3
OLLAMA_MODEL    = "llama3"
OLLAMA_BASE_URL = "http://localhost:11434"

# Session memory — number of past turns kept in LLM context
MAX_HISTORY = 6

# Output sandbox — all file operations are restricted here
OUTPUT_DIR = "./output"
```

---

## Supported Intents & Examples

| Intent | Example Voice Command |
|---|---|
| `create_file` | *"Create a file called notes.txt"* |
| `create_file` | *"Make a folder called projects"* |
| `write_code` | *"Write a Python retry function and save it to retry.py"* |
| `write_code` | *"Generate a JavaScript fetch wrapper"* |
| `summarize` | *"Summarize this text: Python is a high-level language…"* |
| `summarize` | *"Summarize this and save it to summary.txt: …"* *(compound)* |
| `general_chat` | *"What's the difference between async and sync?"* |

---

## Example Pipeline Run

**User says:** *"Create a Python file with a retry function"*

```
1. Whisper transcribes: "Create a Python file with a retry function"
2. Ollama classifies:
      intent:   write_code
      entities: { filename: "retry.py", language: "python",
                  description: "a retry function" }
3. UI shows: "This will write to output/retry.py. Proceed?" [Confirm] [Cancel]
4. code_gen calls Ollama -> generates Python code -> saves to output/retry.py
5. UI displays: generated code with syntax highlighting + file path
```

---

## Bonus Features Implemented

- **Compound Commands** — *"Summarize this and save it to summary.txt"* — multiple intents in a single audio command, executed in sequence.
- **Human-in-the-Loop** — Any `create_file` or `write_code` intent triggers a confirmation dialog in the UI before touching the filesystem.
- **Graceful Degradation** — Silent audio, unintelligible speech, Ollama offline, and unknown intents are all handled cleanly with user-friendly messages.
- **Session Memory** — LLM conversation history (last 6 turns) is maintained for natural multi-turn general chat. The sidebar shows a full action log for the session.

---

## Hardware Notes

### RTX 4060 / 4070 (8 GB VRAM) — Recommended
- Whisper large-v3 uses ~6 GB VRAM — fits comfortably
- Inference: ~2–4 seconds per 10-second audio clip
- No changes needed

### GPU with < 6 GB VRAM
Change in `config.py`:
```python
STT_MODEL_ID = "openai/whisper-medium"   # ~3 GB VRAM
```

### CPU Only (No GPU)
The system auto-detects and falls back to CPU (`DEVICE = "cpu"`). Transcription will take 15–40 seconds per clip depending on length. No config change needed.

### API-Based STT (Alternative)
If your hardware cannot run Whisper locally, you can swap the transcriber for an API call (e.g., Groq Whisper or OpenAI Whisper API). Modify `agent/stt/transcriber.py` and replace `_run_pipeline` with an API call. The rest of the pipeline is unaffected.

---

## Running Tests

```bash
# Test STT pipeline
python -m pytest tests/test_stt.py -v

# Test intent classifier (requires Ollama running)
python -m pytest tests/test_intent.py -v

# Test tool functions
python -m pytest tests/test_tools.py -v
```

---

## Safety

All file operations are **sandboxed to the `output/` directory**. Path traversal attempts (e.g. `../../system.py`) are detected and blocked in `agent/tools/file_ops.py`. The agent cannot read, modify, or delete any file outside `output/`.

---

## Key Dependencies

| Package | Purpose |
|---|---|
| `transformers` | HuggingFace Whisper pipeline |
| `torch` | PyTorch (GPU acceleration) |
| `soundfile` | Audio loading / decoding |
| `streamlit` | Web UI framework |
| `streamlit-audiorecorder` | In-browser microphone recording |
| `requests` | Ollama REST API client |
| `ollama` | Official Ollama Python client |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
