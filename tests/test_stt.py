"""
test_stt.py — Quick sanity-check for the STT module.

Run from project root:
    python test_stt.py path/to/audio.wav

If no file is provided, it generates a short synthetic sine tone
(won't produce real text, but confirms the pipeline loads correctly).
"""

import sys
import time
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.stt.transcriber import Transcriber
from config import DEVICE


def test_with_file(path: str) -> None:
    print(f"\n{'='*50}")
    print(f"  Voice AI Agent — STT Test")
    print(f"  Device : {DEVICE}")
    print(f"  File   : {path}")
    print(f"{'='*50}\n")

    t = Transcriber()

    print("Loading model (first run downloads ~3GB)...")
    start = time.time()
    result = t.transcribe(path)
    elapsed = time.time() - start

    print(f"\n Done in {elapsed:.1f}s")
    print(f"   Success  : {result.success}")
    print(f"   Language : {result.language}")
    if result.warning:
        print(f"   Warning  : {result.warning}")
    print(f"\n Transcription:\n   {result.text or '[empty]'}\n")


def test_synthetic() -> None:
    """Test with a 440Hz sine tone — confirms pipeline loads, text will be empty/junk."""
    print(f"\n{'='*50}")
    print(f"  Voice AI Agent — STT Synthetic Test")
    print(f"  Device : {DEVICE}")
    print(f"  Input  : synthetic 440Hz sine tone (2s)")
    print(f"{'='*50}\n")

    sr = 16000
    duration = 2.0
    t_arr = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    audio = 0.3 * np.sin(2 * np.pi * 440 * t_arr)

    transcriber = Transcriber()
    print("Loading model...")
    start = time.time()
    result = transcriber.transcribe(audio)
    elapsed = time.time() - start

    print(f"\n Done in {elapsed:.1f}s")
    print(f"   Success  : {result.success}")
    if result.warning:
        print(f"   Warning  : {result.warning}")
    print(f"   Text     : {result.text or '[empty — expected for tone input]'}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_with_file(sys.argv[1])
    else:
        test_synthetic()
