# Setup Guide

This project contains two components that share the same Python environment:

| Component | Entry point | What it does |
|---|---|---|
| Voice Agent | `voice_agent.py` | Real-time speech conversation via Gemini |
| RAG Pipeline | `rag_pipeline.py` | Document Q&A with chunk-overlap retrieval |

---

## Prerequisites

| Tool | Minimum version | Install link |
|---|---|---|
| Python | 3.10 | https://python.org/downloads |
| pip | 23+ | bundled with Python |
| PortAudio | any | see platform notes below |
| Google Cloud project | — | https://console.cloud.google.com |

---

## Step 1 — Install PortAudio (required by PyAudio)

PyAudio wraps the PortAudio C library. Install it **before** running `pip install`.

**macOS (Homebrew):**
```bash
brew install portaudio
```

**Ubuntu / Debian:**
```bash
sudo apt-get update && sudo apt-get install -y portaudio19-dev
```

**Windows:**
PyAudio ships pre-compiled wheels for Windows — no separate PortAudio install needed. If the pip install fails, use the unofficial wheel:
```
pip install pipwin
pipwin install pyaudio
```

---

## Step 2 — Create and activate a virtual environment

```bash
# From the project root (voice-agent/)
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

---

## Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

> **Apple Silicon (M1/M2/M3) note:** If `faiss-cpu` fails to build, install via conda:
> ```bash
> conda install -c conda-forge faiss-cpu
> ```

---

## Step 4 — Get a Gemini API key

1. Go to [Google AI Studio](https://aistudio.google.com/apikey).
2. Click **Create API key**.
3. Copy the key — you'll add it to `.env` in the next step.

The Gemini API key is used by **both** the voice agent (chat) and the RAG pipeline (embeddings + generation).

---

## Step 5 — Set up Google Cloud credentials (Voice Agent only)

The voice agent uses two Google Cloud APIs that require a service account:

- **Cloud Speech-to-Text** — streaming microphone transcription
- **Cloud Text-to-Speech** — neural voice synthesis

### Enable the APIs

```bash
gcloud services enable speech.googleapis.com texttospeech.googleapis.com
```

Or enable them in the console:
- https://console.cloud.google.com/apis/library/speech.googleapis.com
- https://console.cloud.google.com/apis/library/texttospeech.googleapis.com

### Create a service account key

1. Go to **IAM & Admin → Service Accounts** in the Cloud Console.
2. Click **Create Service Account**, give it a name (e.g. `voice-agent`).
3. Grant the roles: **Cloud Speech Client**, **Cloud Text-to-Speech Client**.
4. Click **Keys → Add Key → Create new key → JSON**.
5. Download the JSON file and store it somewhere safe (e.g. `~/keys/gcp-key.json`).

---

## Step 6 — Configure environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
GEMINI_API_KEY=AIza...your_key_here...
GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/to/gcp-key.json
```

> On Windows use forward slashes or escape backslashes:
> `GOOGLE_APPLICATION_CREDENTIALS=C:/Users/you/keys/gcp-key.json`

---

## Step 7 — Run the Voice Agent

```bash
python voice_agent.py
```

You should see:

```
=======================================================
  🔊  Real-Time Voice Agent  (Gemini + Google TTS)
=======================================================
Initializing… (first response may be slightly delayed)

🎙️  Listening… (say something, Ctrl+C to quit)
```

Speak naturally. The agent will transcribe your speech, send it to Gemini, and speak the reply back to you. Press **Ctrl+C** to exit.

### Troubleshooting the voice agent

| Symptom | Fix |
|---|---|
| `No such file or directory: gcp-key.json` | Check the path in `GOOGLE_APPLICATION_CREDENTIALS` |
| `PermissionDenied: 403` | Enable the Speech/TTS APIs in your GCP project |
| No audio from microphone | Grant microphone permission to Terminal/Python in System Settings (macOS) |
| Audio playback distorted | Adjust `SAMPLE_RATE` and TTS `sample_rate_hertz` to match your hardware |
| `ALSA lib` warnings on Linux | Normal — suppress with `PYTHONWARNINGS=ignore` |

---

## Step 8 — Run the RAG Pipeline Demo

No additional setup needed beyond the Gemini key:

```bash
python rag_pipeline.py
```

This runs an in-memory demo that indexes built-in text and answers three sample questions. You should see chunk counts, embedding stats, retrieved snippets, and generated answers printed to the terminal.

### Ingest your own documents

```python
from rag_pipeline import RAGPipeline

rag = RAGPipeline(chunk_size=512, chunk_overlap=128, top_k=4)
rag.ingest(["path/to/doc1.txt", "path/to/doc2.txt"])
rag.save()   # optional: persist to faiss.index + chunks.pkl

answer = rag.query("What does the document say about X?")
print(answer)
```

To reload a saved index without re-embedding:

```python
rag = RAGPipeline()
rag.load()
answer = rag.query("Your question here")
```

---

## Project Structure

```
voice-agent/
├── voice_agent.py        # Real-time STT → Gemini → TTS loop
├── rag_pipeline.py       # RAG with chunk overlap + FAISS retrieval
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template
├── .env                  # Your credentials (never commit this)
├── SETUP.md              # This file
└── docs/
    └── RAG_PIPELINE.md   # In-depth RAG & chunk overlap documentation
```

---

## Cost estimates

| API | Free tier | Typical usage |
|---|---|---|
| Gemini 1.5 Flash | 15 req/min, 1M tokens/day free | Negligible for dev |
| Gemini text-embedding-004 | 1 500 req/min free | ~$0.00 for small corpora |
| Cloud Speech-to-Text | 60 min/month free | ~$0.016/min thereafter |
| Cloud Text-to-Speech | 1M chars/month free (WaveNet) | ~$16/1M chars thereafter |

All pricing is approximate and subject to change. See Google's official pricing pages for current rates.
