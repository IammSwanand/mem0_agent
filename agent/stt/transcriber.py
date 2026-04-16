"""
stt/transcriber.py — Speech-to-Text using HuggingFace Whisper large-v3

Hardware: RTX 4060 (8GB VRAM) handles whisper-large-v3 (~6GB VRAM) easily.
No API key needed — runs fully locally on GPU.

Usage:
    from stt.transcriber import Transcriber
    t = Transcriber()
    result = t.transcribe("audio.wav")
    print(result.text)
"""

import os
import io
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

# Import central config
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import (
    DEVICE,
    TORCH_DTYPE,
    STT_MODEL_ID,
    STT_LANGUAGE,
    STT_TASK,
    STT_CHUNK_LENGTH_S,
    STT_BATCH_SIZE,
    SUPPORTED_AUDIO_FORMATS,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    """Holds the output of a transcription call."""
    text: str                      # final transcribed text
    language: Optional[str]        # detected language (if available)
    success: bool                  # False if audio was unintelligible / error
    warning: Optional[str] = None  # human-readable warning message


class Transcriber:
    """
    Wraps HuggingFace Whisper large-v3 for local speech-to-text.

    The pipeline is loaded once at init and reused for all transcriptions,
    avoiding repeated model loading overhead.
    """

    def __init__(self, model_id: str = STT_MODEL_ID, eager_load: bool = False):
        self.model_id = model_id
        self.device = DEVICE
        self._pipe = None  # lazy-loaded on first call (unless eager_load=True)
        logger.info(f"Transcriber ready (device={self.device}, model={self.model_id})")

        if eager_load:
            self.warmup()

    # ── Model loading ──────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        """Load Whisper model and processor into a HuggingFace pipeline."""
        if self._pipe is not None:
            return  # already loaded

        logger.info(f"Loading {self.model_id} on {self.device} ...")

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            torch_dtype=TORCH_DTYPE,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        model.to(self.device)

        processor = AutoProcessor.from_pretrained(self.model_id)

        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            chunk_length_s=STT_CHUNK_LENGTH_S,
            batch_size=STT_BATCH_SIZE,
            torch_dtype=TORCH_DTYPE,
            device=self.device,
        )

        logger.info("Whisper model loaded successfully.")

    # ── Public API ─────────────────────────────────────────────────────────────

    def transcribe(
        self,
        source: Union[str, bytes, np.ndarray],
        language: Optional[str] = STT_LANGUAGE,
    ) -> TranscriptionResult:
        """
        Transcribe audio from a file path, raw bytes, or numpy array.

        Args:
            source:   Path to audio file (str/Path), raw audio bytes, or
                      numpy float32 array (mono, 16kHz).
            language: BCP-47 language code, e.g. "english" or "hindi".
                      Pass None for automatic detection.

        Returns:
            TranscriptionResult with .text and .success fields.
        """
        try:
            self._load_model()
            audio_array, sample_rate = self._load_audio(source)
            return self._run_pipeline(audio_array, sample_rate, language)

        except FileNotFoundError as e:
            return TranscriptionResult(
                text="", success=False, language=None,
                warning=f"Audio file not found: {e}"
            )
        except Exception as e:
            logger.error(f"Transcription failed: {e}", exc_info=True)
            return TranscriptionResult(
                text="", success=False, language=None,
                warning=f"Transcription error: {str(e)}"
            )

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> TranscriptionResult:
        """
        Convenience method: transcribe raw bytes (e.g. from Streamlit file uploader).

        Writes bytes to a temp file, transcribes, then cleans up.
        """
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            return self.transcribe(tmp_path)
        finally:
            os.unlink(tmp_path)  # always clean up temp file

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _load_audio(
        self, source: Union[str, bytes, np.ndarray]
    ) -> tuple[np.ndarray, int]:
        """
        Load audio from various input types into a (float32 array, sample_rate) tuple.
        Resamples to 16kHz mono if needed (Whisper requirement).
        """
        if isinstance(source, np.ndarray):
            # Already a numpy array — assume 16kHz mono float32
            return source.astype(np.float32), 16000

        if isinstance(source, bytes):
            # Raw bytes — write to buffer and read with soundfile
            buffer = io.BytesIO(source)
            audio, sr = sf.read(buffer, dtype="float32")
        else:
            # File path
            source = str(source)
            self._validate_audio_path(source)
            audio, sr = sf.read(source, dtype="float32")

        # Convert stereo → mono
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # Resample to 16kHz if needed
        if sr != 16000:
            audio = self._resample(audio, sr, 16000)

        return audio, 16000

    def _validate_audio_path(self, path: str) -> None:
        """Raise FileNotFoundError or ValueError for bad audio paths."""
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        ext = Path(path).suffix.lower()
        if ext not in SUPPORTED_AUDIO_FORMATS:
            raise ValueError(
                f"Unsupported format '{ext}'. "
                f"Supported: {SUPPORTED_AUDIO_FORMATS}"
            )

    def _resample(self, audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Simple linear interpolation resample (avoids extra deps like librosa)."""
        if orig_sr == target_sr:
            return audio
        duration = len(audio) / orig_sr
        target_len = int(duration * target_sr)
        return np.interp(
            np.linspace(0, len(audio) - 1, target_len),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)

    def _run_pipeline(
        self,
        audio: np.ndarray,
        sample_rate: int,
        language: Optional[str],
    ) -> TranscriptionResult:
        """Run the HuggingFace pipeline and return a TranscriptionResult."""

        # ── Graceful degradation: silent / near-silent audio ──────────────────
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 1e-4:
            return TranscriptionResult(
                text="",
                success=False,
                language=language,
                warning=(
                    "Audio appears to be silent or very quiet. "
                    "Please check your microphone or audio file."
                ),
            )

        # ── Build pipeline kwargs ─────────────────────────────────────────────
        generate_kwargs: dict = {"task": STT_TASK}
        if language:
            generate_kwargs["language"] = language

        result = self._pipe(
            {"array": audio, "sampling_rate": sample_rate},
            generate_kwargs=generate_kwargs,
            return_timestamps=False,
        )

        text: str = result.get("text", "").strip()  # type: ignore

        # ── Graceful degradation: empty / junk transcription ──────────────────
        if not text or len(text) < 2:
            return TranscriptionResult(
                text="",
                success=False,
                language=language,
                warning=(
                    "Could not transcribe audio — the speech may be unintelligible, "
                    "too noisy, or in an unsupported language."
                ),
            )

        detected_lang = result.get("language", language)  # type: ignore
        return TranscriptionResult(text=text, success=True, language=detected_lang)

    # ── Utility ───────────────────────────────────────────────────────────────

    def warmup(self) -> None:
        """
        Eagerly load the model AND run a tiny dummy inference to pre-compile
        CUDA kernels and JIT graphs. This eliminates the 2-3 minute lag on
        the first real transcription.

        Call this once at app startup (inside a loading spinner).
        """
        self._load_model()

        # Run a short silent audio through the pipeline to warm up CUDA.
        # 0.5 seconds of silence at 16kHz is enough to trigger compilation.
        dummy_audio = np.zeros(8000, dtype=np.float32)  # 0.5s of silence
        try:
            self._pipe(
                {"array": dummy_audio, "sampling_rate": 16000},
                generate_kwargs={"task": STT_TASK},
                return_timestamps=False,
            )
            logger.info("Whisper warmup complete — CUDA kernels compiled.")
        except Exception as e:
            # Warmup failure is non-fatal; the first real call will just be slower
            logger.warning(f"Whisper warmup inference failed (non-fatal): {e}")

    def unload(self) -> None:
        """Free GPU memory by unloading the model."""
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            if self.device == "cuda":
                torch.cuda.empty_cache()
            logger.info("Whisper model unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    def __repr__(self) -> str:
        return (
            f"Transcriber(model={self.model_id!r}, "
            f"device={self.device!r}, loaded={self.is_loaded})"
        )
