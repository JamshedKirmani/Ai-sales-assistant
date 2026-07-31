"""
STT (Speech-to-Text) Module.

Purpose: Convert recorded audio (numpy array) into text using faster-whisper
(CTranslate2-based and CPU-optimized).
"""

import numpy as np
from faster_whisper import WhisperModel

try:
    from src.config import STT_MODEL_SIZE, STT_COMPUTE_TYPE, STT_LANGUAGE
except ImportError:
    from config import STT_MODEL_SIZE, STT_COMPUTE_TYPE, STT_LANGUAGE


class STTEngine:
    def __init__(self):
        print(f"Loading Whisper STT model ({STT_MODEL_SIZE})...")
        self.model = WhisperModel(
            STT_MODEL_SIZE,
            device="cpu",
            compute_type=STT_COMPUTE_TYPE
        )
        print("STT model loaded.")

    def transcribe(self, audio: np.ndarray) -> str:
        """
        audio: numpy float32 array, 16kHz mono (jo vad.py se aata hai)
        Returns: transcribed text as a string
        """
        if len(audio) == 0:
            return ""

        segments, info = self.model.transcribe(
            audio,
            language=STT_LANGUAGE,   # None = auto-detect
            beam_size=5,
            vad_filter=True,          # Whisper also uses its own internal VAD for extra safety and silence trimming
        )

        text = " ".join(segment.text.strip() for segment in segments)
        return text.strip()


if __name__ == "__main__":
    # Test: record audio first from vad.py, then transcribe it here
    try:
        from src.vad import VoiceRecorder
    except ImportError:
        from vad import VoiceRecorder

    recorder = VoiceRecorder()
    stt = STTEngine()

    print("\nBolna shuru karo (test ke liye)...")
    audio = recorder.record_until_silence()

    if len(audio) == 0:
        print("No audio was recorded.")
    else:
        text = stt.transcribe(audio)
        print(f"\nTranscribed text: '{text}'")