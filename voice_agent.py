"""
Real-Time Voice Agent
=====================
Uses Google Speech-to-Text (streaming) for microphone input,
Google Gemini for conversational AI, and Google Cloud Text-to-Speech
for spoken responses.

Flow: Microphone → STT → Gemini → TTS → Speaker
"""

import os
import queue
import sys
import threading
import time
from io import BytesIO

import pyaudio
from dotenv import load_dotenv
from google.cloud import speech, texttospeech
import google.generativeai as genai

load_dotenv()

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
SAMPLE_RATE = 16000          # Hz – required by Google STT
CHUNK_SIZE = 1600            # ~100 ms of audio per chunk
CHANNELS = 1
SILENCE_TIMEOUT = 1.5        # seconds of silence before processing
LANGUAGE_CODE = "en-US"

SYSTEM_PROMPT = (
    "You are a friendly, concise voice assistant. "
    "Keep answers short (1-3 sentences) unless the user asks for detail. "
    "Avoid markdown, bullet points, or special characters in responses "
    "because your output will be converted directly to speech."
)

# ──────────────────────────────────────────────
# Gemini setup
# ──────────────────────────────────────────────
if not GEMINI_API_KEY:
    sys.exit("ERROR: Set GEMINI_API_KEY in your .env file.")

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    system_instruction=SYSTEM_PROMPT,
)
chat_session = model.start_chat(history=[])


# ──────────────────────────────────────────────
# Google Cloud clients
# ──────────────────────────────────────────────
stt_client = speech.SpeechClient()
tts_client = texttospeech.TextToSpeechClient()

stt_config = speech.RecognitionConfig(
    encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
    sample_rate_hertz=SAMPLE_RATE,
    language_code=LANGUAGE_CODE,
    enable_automatic_punctuation=True,
    model="latest_short",
)
streaming_config = speech.StreamingRecognitionConfig(
    config=stt_config,
    interim_results=True,
)

tts_voice = texttospeech.VoiceSelectionParams(
    language_code=LANGUAGE_CODE,
    ssml_gender=texttospeech.SsmlVoiceGender.NEUTRAL,
    name="en-US-Journey-F",          # Natural-sounding Journey voice
)
tts_audio_config = texttospeech.AudioConfig(
    audio_encoding=texttospeech.AudioEncoding.LINEAR16,
    sample_rate_hertz=24000,
    speaking_rate=1.05,
    pitch=0.0,
)


# ──────────────────────────────────────────────
# Audio helpers
# ──────────────────────────────────────────────
audio_queue: queue.Queue[bytes] = queue.Queue()
is_speaking = threading.Event()       # True while TTS audio is playing


def mic_stream_generator():
    """Yield raw PCM chunks from the microphone, skipping frames while TTS plays."""
    p = pyaudio.PyAudio()
    stream = p.open(
        format=pyaudio.paInt16,
        channels=CHANNELS,
        rate=SAMPLE_RATE,
        input=True,
        frames_per_buffer=CHUNK_SIZE,
    )
    print("\n🎙️  Listening… (say something, Ctrl+C to quit)\n")
    try:
        while True:
            data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
            if not is_speaking.is_set():
                yield data
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()


def play_audio(pcm_bytes: bytes, sample_rate: int = 24000):
    """Play raw LINEAR16 PCM audio bytes through the default output device."""
    is_speaking.set()
    p = pyaudio.PyAudio()
    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=sample_rate,
        output=True,
    )
    try:
        stream.write(pcm_bytes)
        # Small buffer drain delay
        time.sleep(0.1)
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
        is_speaking.clear()


# ──────────────────────────────────────────────
# Core pipeline steps
# ──────────────────────────────────────────────
def transcribe_stream():
    """
    Stream mic audio to Google STT and yield final transcript strings.
    Uses interim results to detect when the user has finished speaking.
    """
    requests = (
        speech.StreamingRecognizeRequest(audio_content=chunk)
        for chunk in mic_stream_generator()
    )
    responses = stt_client.streaming_recognize(streaming_config, requests)

    for response in responses:
        for result in response.results:
            if result.is_final:
                transcript = result.alternatives[0].transcript.strip()
                if transcript:
                    yield transcript


def ask_gemini(user_text: str) -> str:
    """Send user text to Gemini and return the assistant reply."""
    print(f"🧑  You: {user_text}")
    response = chat_session.send_message(user_text)
    reply = response.text.strip()
    print(f"🤖  Assistant: {reply}\n")
    return reply


def synthesize_speech(text: str) -> bytes:
    """Convert text to LINEAR16 PCM audio via Google Cloud TTS."""
    synthesis_input = texttospeech.SynthesisInput(text=text)
    response = tts_client.synthesize_speech(
        input=synthesis_input,
        voice=tts_voice,
        audio_config=tts_audio_config,
    )
    return response.audio_content


# ──────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────
def run():
    print("=" * 55)
    print("  🔊  Real-Time Voice Agent  (Gemini + Google TTS)")
    print("=" * 55)
    print("Initializing… (first response may be slightly delayed)")

    try:
        for transcript in transcribe_stream():
            # 1. Get Gemini reply
            reply = ask_gemini(transcript)

            # 2. Convert reply to speech
            audio_bytes = synthesize_speech(reply)

            # 3. Play audio (blocks until done, mic is muted during playback)
            play_audio(audio_bytes)

    except KeyboardInterrupt:
        print("\n👋  Goodbye!")


if __name__ == "__main__":
    run()
