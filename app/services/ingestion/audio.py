"""Transcribe audio into timestamped sentence-sized transcript parts."""

import os
from math import ceil
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq


load_dotenv()


def _format_timestamp(seconds: float) -> str:
    """Format a start time as MM:SS, or HH:MM:SS for long recordings."""
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _field(item: Any, name: str) -> Any:
    """Read a field from either a dictionary or an SDK response object."""
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def _join_words(words: list[str]) -> str:
    """Join word tokens while keeping punctuation attached."""
    sentence = ""
    for word in words:
        if not sentence:
            sentence = word
        elif word[:1].isalnum() and sentence[-1:].isalnum():
            sentence += " " + word
        else:
            sentence += word
    return sentence.strip()


def _sentence_parts_from_words(words: list[Any]) -> list[str]:
    """Group word timings into sentence-sized parts with start/end markers."""
    parts: list[str] = []
    current_words: list[str] = []
    current_start: float | None = None
    current_end: float | None = None
    previous_end: float | None = None

    def flush() -> None:
        nonlocal current_words, current_start, current_end, previous_end

        if current_words and current_start is not None and current_end is not None:
            text = _join_words(current_words)
            if text:
                start_seconds = max(0, int(current_start))
                end_seconds = max(start_seconds + 1, ceil(current_end))
                timestamp = _format_timestamp(current_start)
                parts.append(
                    f"[[timestamp={timestamp};end={end_seconds}]] {text}"
                )

        current_words = []
        current_start = None
        current_end = None
        previous_end = None

    for item in words:
        text = str(_field(item, "word") or _field(item, "text") or "").strip()
        start = _field(item, "start")
        end = _field(item, "end")

        if not text or start is None or end is None:
            continue

        start = float(start)
        end = float(end)

        if current_words and previous_end is not None and start - previous_end > 1.2:
            flush()

        if not current_words:
            current_start = start

        current_words.append(text)
        current_end = end
        previous_end = end

        if text.endswith((".", "?", "!")) or len(current_words) >= 40:
            flush()

    flush()
    return parts


def extract_audio(path: Path) -> list[str]:
    """Transcribe audio and return timestamped sentence-sized parts."""
    audio_path = Path(path)

    if audio_path.stat().st_size > 25 * 1024 * 1024:
        raise ValueError("Audio must be 25 MB or smaller.")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from the project's .env file.")

    client = Groq(api_key=api_key)

    with audio_path.open("rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-large-v3-turbo",
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
            temperature=0.0,
        )

    word_parts = _sentence_parts_from_words(
        list(getattr(transcription, "words", None) or [])
    )
    if word_parts:
        return word_parts

    # Fall back to segment timing if word-level data is unavailable.
    timestamped_segments: list[str] = []
    for segment in getattr(transcription, "segments", None) or []:
        start = _field(segment, "start")
        end = _field(segment, "end")
        text = str(_field(segment, "text") or "").strip()

        if start is None or end is None or not text:
            continue

        start_seconds = max(0, int(float(start)))
        end_seconds = max(start_seconds + 1, ceil(float(end)))
        timestamp = _format_timestamp(float(start))
        timestamped_segments.append(
            f"[[timestamp={timestamp};end={end_seconds}]] {text}"
        )

    if not timestamped_segments:
        raise ValueError("Groq returned no timestamped transcript segments.")

    return timestamped_segments