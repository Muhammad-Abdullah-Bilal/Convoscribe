"""Speech-to-text transcription and repetition cleanup using OpenAI Whisper."""

from __future__ import annotations

import gc
import re
from typing import Any, Callable, Optional

import torch
import whisper

NotifyCallback = Optional[Callable[[str, str], None]]


def _emit(notify: NotifyCallback, level: str, message: str) -> None:
    if notify is not None:
        notify(level, message)


def clean_transcript_repetitions(text: str, notify: NotifyCallback = None) -> str:
    """Remove duplicate or near-duplicate sentences and normalize punctuation."""
    if not text or len(text) < 20:
        return text

    try:
        sentences = re.split(r"[.!?]+", text)
        cleaned_sentences = []
        seen_sentences: set[str] = set()

        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 5:
                continue

            normalized = re.sub(r"\s+", " ", sentence.lower().strip())
            if normalized in seen_sentences:
                continue

            is_repetition = False
            words_current = set(normalized.split())
            for seen in seen_sentences:
                words_seen = set(seen.split())
                if words_current and words_seen:
                    overlap = len(words_current.intersection(words_seen))
                    total_unique = len(words_current.union(words_seen))
                    similarity = overlap / total_unique if total_unique > 0 else 0.0
                    if similarity > 0.8:
                        is_repetition = True
                        break

            if not is_repetition:
                cleaned_sentences.append(sentence)
                seen_sentences.add(normalized)

        cleaned_text = ". ".join(cleaned_sentences)
        if cleaned_text and not cleaned_text.endswith("."):
            cleaned_text += "."

        cleaned_text = re.sub(r"\s+", " ", cleaned_text)
        cleaned_text = re.sub(r"\.+", ".", cleaned_text)
        cleaned_text = re.sub(r"\s*\.\s*", ". ", cleaned_text)

        return cleaned_text.strip()
    except Exception as exc:
        _emit(notify, "warning", f"   ⚠️ Transcript cleaning failed: {exc}")
        return text


def transcribe_audio(
    audio_path: str,
    model_name: str = "base",
    notify: NotifyCallback = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Transcribe audio with Whisper and return cleaned text plus segment metadata."""
    _emit(notify, "info", "🎤 Starting enhanced transcription...")
    model = None
    try:
        _emit(notify, "write", f"   📥 Loading Whisper {model_name} model (optimized for memory)...")
        model = whisper.load_model(model_name)

        _emit(notify, "write", "   🔄 Transcribing...")
        result = model.transcribe(
            audio_path,
            language="en",
            task="transcribe",
            temperature=0.0,
            best_of=1,
            beam_size=5,
            initial_prompt="This is a professional business meeting with clear speech.",
            word_timestamps=True,
            condition_on_previous_text=True,
        )

        transcript = result["text"].strip()
        segments = result.get("segments", [])
        cleaned_transcript = clean_transcript_repetitions(transcript, notify=notify)

        _emit(notify, "success", "   ✅ Transcription completed!")
        return cleaned_transcript, segments
    except Exception as exc:
        _emit(notify, "error", f"   ❌ Transcription failed: {exc}")
        _emit(notify, "info", "   🔄 Falling back to basic transcription settings...")
        try:
            if model is None:
                model = whisper.load_model(model_name)
            result = model.transcribe(audio_path, language="en", temperature=0.0)
            cleaned_transcript = clean_transcript_repetitions(
                result["text"].strip(), notify=notify
            )
            return cleaned_transcript, result.get("segments", [])
        except Exception as fallback_exc:
            _emit(notify, "error", f"   ❌ Fallback failed: {fallback_exc}")
            return "Error: Could not transcribe audio.", []
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
