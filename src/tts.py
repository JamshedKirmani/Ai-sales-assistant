"""
TTS (Text-to-Speech) Module -- Piper TTS based.

Purpose: Convert the LLM's text response into speech and play it through the speakers.
Piper is very fast on CPU (near real-time) and works fully offline, which fits our requirements well.
"""

import io
import wave
import numpy as np
import sounddevice as sd
from piper import PiperVoice

try:
    from src.config import TTS_MODEL_PATH, TTS_CONFIG_PATH
except ImportError:
    from config import TTS_MODEL_PATH, TTS_CONFIG_PATH


class TTSEngine:
    def __init__(self):
        print(f"Loading Piper TTS voice: {TTS_MODEL_PATH}")
        self.voice = PiperVoice.load(TTS_MODEL_PATH, config_path=TTS_CONFIG_PATH)
        print("TTS voice loaded.")

    def speak(self, text: str):
        """
        Synthesize the text into audio and play it directly through the speakers.
        (It does not save a file, to keep the response low-latency and real-time.)
        """
        if not text.strip():
            return

        # Piper outputs WAV format, so we build it in memory
        # (no need to save it to disk, which reduces latency)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            self.voice.synthesize_wav(text, wav_file)

        buf.seek(0)
        with wave.open(buf, "rb") as wf:
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            audio_bytes = wf.readframes(n_frames)

        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_float = audio_int16.astype(np.float32) / 32768.0

        sd.play(audio_float, sample_rate)
        sd.wait()   # Wait until playback finishes so the next step does not overlap with it

    def save_to_file(self, text: str, output_path: str):
        """For testing/debugging -- save the audio to a file instead of playing it."""
        with wave.open(output_path, "wb") as wav_file:
            self.voice.synthesize_wav(text, wav_file)


if __name__ == "__main__":
    tts = TTSEngine()
    print("Speaking test sentence...")
    tts.speak("The Smart Watch Fitness Band costs 4200 rupees.")
    print("Done.")