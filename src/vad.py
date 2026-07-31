"""
VAD (Voice Activity Detection) Module -- Silero VAD based.

Kaam: Microphone se continuously chhote-chhote audio frames sunta hai,
har frame ko Silero VAD model se check karta hai "ismein awaaz hai ya
khamoshi", aur jab user ek continuous "silence duration" tak chup rehta
hai to recording rok deta hai.

IMPORTANT: Mic stream ko session ki shuruwat mein EK dafa khola jata hai
aur poori session mein khula rehta hai (baar baar band/khol nahi hota).
Isse har utterance se pehle "device warm-up lag" nahi hota, jo pehle
shuru ke words cut kar raha tha.
"""

import numpy as np
import torch
import sounddevice as sd
from silero_vad import load_silero_vad

try:
    from src.config import (
        SAMPLE_RATE, SILERO_FRAME_SIZE, SILERO_SPEECH_THRESHOLD,
        SILENCE_DURATION_TO_STOP, MAX_RECORDING_SECONDS
    )
except ImportError:
    from config import (
        SAMPLE_RATE, SILERO_FRAME_SIZE, SILERO_SPEECH_THRESHOLD,
        SILENCE_DURATION_TO_STOP, MAX_RECORDING_SECONDS
    )

# Bohot chhoti "speech" detection ko ignore karne ke liye -- ye Whisper ke
# noise-par-hallucination (jaise "Thank you") ko rokta hai. Agar recorded
# speech isse kam hai, use bilkul discard kar dete hain.
MIN_SPEECH_FRAMES = 8   # ~8 * 32ms = ~256ms se kam speech = discard


class VoiceRecorder:
    def __init__(self):
        print("Loading Silero VAD model (ek dafa hoga)...")
        # ONNX backend PyTorch se kaafi fast hai -- isse har frame ka VAD check
        # jaldi complete hota hai, aur mic ka audio buffer "overflow" hone ka
        # risk kam ho jata hai (jo garbled/choppy audio ki asal wajah tha)
        self.model = load_silero_vad(onnx=True)
        self.frame_size = SILERO_FRAME_SIZE
        self.silence_frames_needed = int(
            SILENCE_DURATION_TO_STOP * SAMPLE_RATE / self.frame_size
        )
        self.max_frames = int(MAX_RECORDING_SECONDS * SAMPLE_RATE / self.frame_size)

        # Stream ko yahan EK dafa khol dete hain aur poori session mein khula rakhte hain
        print("Opening microphone stream...")
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=self.frame_size
        )
        self.stream.start()
        print("Microphone ready.")

    def _is_speech(self, audio_chunk_int16: np.ndarray) -> bool:
        """Ek frame (512 samples) le kar Silero se speech probability nikaalta hai."""
        audio_float = audio_chunk_int16.astype(np.float32).flatten() / 32768.0
        tensor_chunk = torch.from_numpy(audio_float)
        with torch.no_grad():
            speech_prob = self.model(tensor_chunk, SAMPLE_RATE).item()
        return speech_prob >= SILERO_SPEECH_THRESHOLD

    def record_until_silence(self, stop_check=None) -> np.ndarray:
        """
        Already-open stream se record karta hai jab tak user bolna shuru na
        kare aur phir khatam na kare (silence duration tak chup rehne par).
        Bohot chhoti (noise jaisi) recordings ko discard kar deta hai.

        stop_check: optional callable jo True return kare to recording turant
        rok di jati hai (UI ke "Stop" button ko turant responsive banane ke liye --
        warna ye call max 15 seconds tak block kar sakti thi).

        Returns: numpy array (float32, 16kHz mono) -- seedha STT ko diya ja sakta hai
        """
        print("Sun raha hoon... (bolna shuru karein)")

        recorded_frames = []
        num_speech_frames = 0
        num_silent_frames = 0
        has_started_speaking = False

        self.model.reset_states()  # naye recording ke liye VAD ki internal state reset

        for _ in range(self.max_frames):
            if stop_check is not None and stop_check():
                print("Recording cancel hui (stop request mili).")
                return np.array([], dtype=np.float32)

            audio_chunk, _ = self.stream.read(self.frame_size)
            is_speech = self._is_speech(audio_chunk)

            if is_speech:
                has_started_speaking = True
                num_silent_frames = 0
                num_speech_frames += 1
                recorded_frames.append(audio_chunk.copy())
            elif has_started_speaking:
                num_silent_frames += 1
                recorded_frames.append(audio_chunk.copy())
                if num_silent_frames >= self.silence_frames_needed:
                    break
            # Agar abhi tak bola hi nahi, to bas wait karo

        print("Recording khatam.")

        # Bohot chhoti "speech" (noise/pop se trigger hui) ko discard karo --
        # isse Whisper ka "Thank you" jaisa hallucination rukta hai
        if not recorded_frames or num_speech_frames < MIN_SPEECH_FRAMES:
            return np.array([], dtype=np.float32)

        full_audio = np.concatenate(recorded_frames, axis=0).flatten()
        audio_float = full_audio.astype(np.float32) / 32768.0
        return audio_float

    def close(self):
        """Session khatam hone par stream band karo."""
        self.stream.stop()
        self.stream.close()


if __name__ == "__main__":
    recorder = VoiceRecorder()
    audio = recorder.record_until_silence()
    print(f"Recorded {len(audio) / SAMPLE_RATE:.2f} seconds of audio")

    import soundfile as sf
    sf.write("test_recording.wav", audio, SAMPLE_RATE)
    print("Saved to test_recording.wav")

    recorder.close()