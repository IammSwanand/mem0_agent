"""
config.py — Central configuration for Voice AI Agent
All model names, paths, and settings live here.
"""

import os
import torch

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# ── STT (Whisper) ─────────────────────────────────────────────────────────────
# whisper-large-v3 runs comfortably on RTX 4060 (8GB VRAM, ~6GB used)
# Downgrade to "openai/whisper-medium" if VRAM is tight
STT_MODEL_ID = "openai/whisper-large-v3"
STT_LANGUAGE = "english"          # set None for auto-detect
STT_TASK     = "transcribe"       # "transcribe" or "translate"
STT_CHUNK_LENGTH_S = 30           # seconds per audio chunk
STT_BATCH_SIZE     = 8            # reduce to 4 if OOM on GPU

# ── LLM / Intent (Ollama) ─────────────────────────────────────────────────────
OLLAMA_BASE_URL  = "http://localhost:11434"
OLLAMA_MODEL     = "llama3"       # run: ollama pull llama3
OLLAMA_TIMEOUT   = 60             # seconds

# ── Supported intents ─────────────────────────────────────────────────────────
INTENTS = [
    "create_file",    # create a blank file or folder
    "move_file",      # move/rename a file or folder
    "write_code",     # generate code and save to file
    "summarize",      # summarize provided text
    "general_chat",   # open-ended conversation
]
FALLBACK_INTENT = "general_chat"

# ── Tool / File Safety ────────────────────────────────────────────────────────
# ALL file operations are restricted to this folder — no system overwrites
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Session memory ────────────────────────────────────────────────────────────
MAX_HISTORY = 6   # number of past (user, assistant) turns to keep in context

# ── Supported audio formats ───────────────────────────────────────────────────
SUPPORTED_AUDIO_FORMATS = [".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"]
