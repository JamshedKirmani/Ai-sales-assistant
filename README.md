# Offline Voice Product Assistant

A fully offline, voice-to-voice AI agent that answers product questions using a company-defined Excel knowledge base. Built for CPU-only, low-resource hardware (8GB RAM), with a strict no-hallucination policy and a desktop UI for non-technical users.

---

## Features

- **100% Offline** — no internet required after initial model download
- **Voice-to-voice interaction** — speak naturally, get spoken answers back
- **Strict RAG (Retrieval-Augmented Generation)** — answers only from the provided Excel data, never invents information
- **Refreshable knowledge base** — upload a new Excel file anytime through the UI, no code changes or restarts needed
- **Natural turn-taking** — automatic silence detection (VAD), no push-to-talk button required
- **Conversation memory** — handles short follow-up questions ("What about its warranty?") within a session
- **CPU-optimized** — every model chosen and configured to run comfortably on 8GB RAM, no GPU required
- **Modular architecture** — each capability (STT, TTS, VAD, retrieval, LLM) is an independent, swappable component
- **Desktop GUI** — simple PyQt5 interface, no terminal needed for end users

---

## Architecture

```
User speaks
   |
   v
[VAD: Silero]  --> detects speech vs. silence, records only while user talks
   |
   v
[STT: faster-whisper]  --> converts speech to English text
   |
   v
[RAG Pipeline]
   |--> [Retriever: FAISS + sentence-transformers]  --> finds relevant Excel rows
   |--> [LLM: Qwen2.5-3B-Instruct via llama.cpp]     --> generates grounded answer
   |
   v
[TTS: Piper]  --> converts answer text to speech
   |
   v
User hears the response
```

All of the above is orchestrated as a **LangGraph** state machine (`src/orchestrator.py`), making the flow easy to inspect, debug, and extend.

---

## Project Structure

```
Voice-agent/
├── knowledge_base/
│   ├── raw_excel/          # Active Excel knowledge base file lives here
│   └── vector_store/       # FAISS index + metadata (auto-generated)
│
├── models/                 # Downloaded local models (LLM, TTS voice)
│   ├── qwen2.5-3b-instruct-q4_k_m.gguf
│   ├── en_US-lessac-medium.onnx
│   └── en_US-lessac-medium.onnx.json
│
├── src/
│   ├── config.py           # All settings in one place (paths, model params, thresholds)
│   ├── data_loader.py       # Parses Excel into text chunks
│   ├── retriever.py         # Embeddings + FAISS build/search
│   ├── llm_engine.py         # Local LLM wrapper (llama.cpp) + strict system prompt
│   ├── rag_pipeline.py       # Combines retriever + LLM, handles follow-up context
│   ├── vad.py                # Microphone recording + Silero VAD (silence detection)
│   ├── stt.py                # Speech-to-text (faster-whisper)
│   ├── tts.py                # Text-to-speech (Piper)
│   └── orchestrator.py       # LangGraph state machine tying everything together
│
├── ui/
│   └── main_window.py        # PyQt5 desktop interface
│
├── main.py                   # Entry point (launches the desktop UI)
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/Mac
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> `torch` is installed via the CPU-only wheel index (already configured in `requirements.txt`) to avoid downloading unnecessary GPU/CUDA files.

### 3. Download the local models

**LLM (Qwen2.5-3B-Instruct, quantized GGUF, ~2.1GB):**
Download `qwen2.5-3b-instruct-q4_k_m.gguf` from
`https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/main`
and place it at:
```
models/qwen2.5-3b-instruct-q4_k_m.gguf
```

**TTS Voice (Piper, ~60MB):**
```bash
python -m piper.download_voices en_US-lessac-medium --data-dir models
```

**STT model (faster-whisper):** downloads automatically on first run (~150MB, cached afterward).

### 4. Add your knowledge base

Place your product Excel file in:
```
knowledge_base/raw_excel/
```

### 5. Run

```bash
python main.py
```

This launches the desktop UI. Click **Start Listening** (first launch takes ~20-30 seconds to load all models), then speak your question.

---

## How the Knowledge Base Works

Each row of the Excel file is converted into a natural-language sentence, embedded into a vector, and stored in a FAISS index. When a question comes in:

1. The question is embedded the same way
2. FAISS finds the most similar rows (by meaning, not just keywords)
3. If the best match is below a similarity threshold, the system **refuses to answer** rather than guessing
4. Only the retrieved rows are given to the LLM, with a strict instruction to answer only from that context

This is what prevents hallucination: the LLM is never allowed to answer from its own general knowledge — only from what was retrieved.

### Updating the Knowledge Base

Click **Update Knowledge Base (Excel)** in the UI, select a new `.xlsx` file, and the system re-indexes automatically — no restart, no code changes.

---

## Configuration

All tunable settings live in `src/config.py`:

| Setting | Purpose |
|---|---|
| `TOP_K` | How many matching rows to retrieve per query |
| `SIMILARITY_THRESHOLD` | Minimum confidence to accept a match (raise to reduce false positives, lower to be more lenient) |
| `LLM_CONTEXT_SIZE`, `LLM_THREADS`, `LLM_MAX_TOKENS` | LLM performance tuning for your CPU |
| `SILENCE_DURATION_TO_STOP` | How long the user must pause before recording stops |
| `MAX_HISTORY_TURNS` (in `orchestrator.py`) | How many past exchanges are remembered |

---

## Known Limitations

- **English only** — STT is currently configured for English input (`STT_LANGUAGE = "en"`). Speaking in Urdu or mixed Roman Urdu produces unreliable transcriptions and was intentionally disabled in favor of consistent accuracy.
- **No dedicated noise suppression** — VAD (Silero) filters out silence, but does not actively cancel background noise (fans, traffic, etc.). Works best in a reasonably quiet environment.
- **Aggregation questions** ("What's the cheapest product?") are not supported by the retrieval system, since these require computing over the full dataset rather than semantic search. The system correctly refuses rather than guessing.
- **Conversation memory is short-term only** (last 3 exchanges), reset when the app restarts.

---

## Troubleshooting

**`OSError: DLL initialization routine failed` (torch / c10.dll)**
Caused by PyQt5 and torch conflicting when PyQt5 is imported first. Fixed by importing `torch` at the very top of `main.py`, before any PyQt5 import.

**`PortAudio library not found`**
Install/reinstall `sounddevice`; on Windows this should bundle PortAudio automatically. Ensure no antivirus is blocking DLL access to the venv folder.

**`webrtcvad` fails to build on Windows**
Requires Microsoft C++ Build Tools to compile. This project uses **Silero VAD** instead, which is pure Python/PyTorch and needs no compilation.

**UI freezes while agent is running**
Should not happen — the voice loop runs in a background `QThread`. If it does, check that no blocking call was added directly to the main UI thread.

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | Qwen2.5-3B-Instruct (GGUF, Q4_K_M) via `llama-cpp-python` |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) |
| Vector Store | FAISS (CPU) |
| STT | faster-whisper (CTranslate2, `base` model) |
| TTS | Piper (`en_US-lessac-medium`) |
| VAD | Silero VAD |
| Orchestration | LangGraph |
| UI | PyQt5 |
| Knowledge Base | Excel (`.xlsx`) via `pandas` + `openpyxl` |

---

## Author

Built by Iram Fatima (Eram) as a portfolio project demonstrating offline RAG pipelines, local LLM deployment, and full-stack AI agent architecture — from data ingestion to voice interaction to desktop deployment.