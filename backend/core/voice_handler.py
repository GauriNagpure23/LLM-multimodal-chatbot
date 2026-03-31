"""
voice_handler.py  —  Fast voice-to-text using Groq Whisper (primary)
                      with Google STT fallback.
"""

import io
import os
import requests
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
WHISPER_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
WHISPER_MODEL = "whisper-large-v3-turbo"  # Fastest Groq model


def transcribe_groq(audio_bytes: bytes, filename: str = "audio.wav") -> str:
    """
    Primary: Groq Whisper API — very fast (~1-2s for short clips).
    Falls back to Google STT if Groq is unavailable.
    """
    if not audio_bytes:
        return ""

    if not GROQ_API_KEY:
        return _transcribe_google(audio_bytes)

    try:
        files = {"file": (filename, audio_bytes, "audio/wav")}
        data = {
            "model": WHISPER_MODEL,
            "response_format": "text",
            "temperature": 0,           # deterministic = faster decode
            "language": "en",           # skip language detection for speed
        }
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}

        r = requests.post(
            WHISPER_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=20,                 # tight timeout — fast model
        )

        if r.status_code == 200:
            return r.text.strip()

        print(f"Groq Whisper error {r.status_code}:", r.text[:200])

    except requests.Timeout:
        print("Groq Whisper timeout — falling back to Google STT")
    except Exception as e:
        print("Groq Whisper exception:", e)

    return _transcribe_google(audio_bytes)


def _transcribe_google(audio_bytes: bytes) -> str:
    """
    Fallback: Google Speech Recognition (free tier).
    Slower but no API key required.
    """
    if not audio_bytes:
        return ""
    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        audio_file = io.BytesIO(audio_bytes)

        with sr.AudioFile(audio_file) as source:
            # Reduce ambient noise adjustment time for speed
            recognizer.dynamic_energy_threshold = False
            audio_data = recognizer.record(source)

        text = recognizer.recognize_google(audio_data, language="en-US")
        return text.strip()

    except Exception as e:
        print("Google STT error:", e)
        return ""


# Alias for backward compatibility
def transcribe_audio(audio_bytes: bytes) -> str:
    return transcribe_groq(audio_bytes)