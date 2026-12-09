"""Convoscribe core package for meeting transcription, analysis, and export."""

from convoscribe.analysis import (
    create_detailed_summary,
    extract_key_topics,
    extract_takeaways,
    extract_tasks,
    extractive_summary,
    initialize_nltk,
    load_spacy_model,
)
from convoscribe.audio import configure_ffmpeg, optimize_audio
from convoscribe.export import build_meeting_minutes_docx
from convoscribe.transcription import clean_transcript_repetitions, transcribe_audio

__all__ = [
    "build_meeting_minutes_docx",
    "clean_transcript_repetitions",
    "configure_ffmpeg",
    "create_detailed_summary",
    "extract_key_topics",
    "extract_takeaways",
    "extract_tasks",
    "extractive_summary",
    "initialize_nltk",
    "load_spacy_model",
    "optimize_audio",
    "transcribe_audio",
]
