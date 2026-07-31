"""
Central configuration file.
Sab paths aur settings yahan hain — kahin aur hardcode nahi karni.
"""

import os

# ---------- Base Paths ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_EXCEL_DIR = os.path.join(BASE_DIR, "knowledge_base", "raw_excel")
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "knowledge_base", "vector_store")

FAISS_INDEX_PATH = os.path.join(VECTOR_STORE_DIR, "faiss_index.bin")
METADATA_PATH = os.path.join(VECTOR_STORE_DIR, "chunks_metadata.json")

# ---------- Embedding Model ----------
# Chhota, CPU-friendly model (~90MB). Accuracy aur speed ka acha balance.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ---------- Retrieval Settings ----------
TOP_K = 3                     # Kitne top matching rows retrieve karne hain
SIMILARITY_THRESHOLD = 0.35   # Isse kam score = "not relevant enough" (hallucination rokne ke liye)

# ---------- Chunking ----------
# Hamare case mein har Excel row apne aap mein ek "chunk" hai (chhota, self-contained data hai)

# ---------- LLM Settings ----------
MODELS_DIR = os.path.join(BASE_DIR, "models")
LLM_MODEL_PATH = os.path.join(MODELS_DIR, "qwen2.5-3b-instruct-q4_k_m.gguf")

LLM_CONTEXT_SIZE = 2048   # Chhota context -> kam RAM, tez response (humein zyada context ki zaroorat nahi)
LLM_THREADS = 4           # Apne CPU cores ke hisab se adjust karo (os.cpu_count() se check karo)
LLM_MAX_TOKENS = 150      # Jawab chhota rakhna hai (voice ke liye, lamba jawab bolne me ajeeb lagega)

# ---------- STT (Speech-to-Text) Settings ----------
STT_MODEL_SIZE = "small"      # tiny/base/small -- "small" behtar accuracy deta hai, 8GB RAM me abhi bhi fit hai
STT_COMPUTE_TYPE = "int8"     # int8 = CPU pe sabse fast, kam RAM
STT_LANGUAGE = "en"           # English fix kar diya (user English mein bolega) -- auto-detect se tez aur zyada accurate
STT_TASK = "transcribe"       # Ab translate ki zaroorat nahi kyunke input hamesha English hoga

# ---------- Audio / VAD Settings ----------
SAMPLE_RATE = 16000           # Whisper aur Silero VAD dono ko 16kHz audio chahiye
SILERO_FRAME_SIZE = 512       # Silero VAD ki fixed requirement hai 16kHz par (32ms)
SILERO_SPEECH_THRESHOLD = 0.5    # 0-1 ke beech, ismein zyada = strict (kam false positives)
SILENCE_DURATION_TO_STOP = 1.0   # Itni der chup rehne par recording khatam maan lo (seconds)
MAX_RECORDING_SECONDS = 15       # Safety limit -- itni der se zyada kabhi record na ho
MIN_SPEECH_DURATION = 0.4        # Isse chhoti recording ko "noise ka false trigger" maan kar ignore karo

# ---------- TTS (Text-to-Speech) Settings ----------
TTS_VOICE_NAME = "en_US-lessac-medium"   # Natural sounding, CPU-fast English voice (~60MB)
TTS_MODEL_PATH = os.path.join(MODELS_DIR, f"{TTS_VOICE_NAME}.onnx")
TTS_CONFIG_PATH = os.path.join(MODELS_DIR, f"{TTS_VOICE_NAME}.onnx.json")