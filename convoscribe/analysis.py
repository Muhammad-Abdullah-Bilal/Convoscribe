"""NLP analysis utilities: summarization, key topics, takeaways, and action items."""

from __future__ import annotations

import gc
import heapq
import logging
import os
import re
import subprocess
import sys
import warnings
from collections import Counter
from typing import Any, Callable, Optional

import nltk
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from transformers import pipeline

# Suppress noisy Hugging Face / transformers warnings at import time.
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
try:
    import transformers

    transformers.utils.logging.set_verbosity_error()
except Exception:
    pass

NotifyCallback = Optional[Callable[[str, str], None]]


def _emit(notify: NotifyCallback, level: str, message: str) -> None:
    if notify is not None:
        notify(level, message)


def initialize_nltk(notify: NotifyCallback = None) -> None:
    """Download required NLTK tokenizers and stopword corpora if missing."""
    try:
        for resource in ("punkt", "punkt_tab", "stopwords"):
            nltk.download(resource, quiet=True)
    except Exception as exc:
        _emit(notify, "error", f"Error downloading NLTK data: {exc}")


def load_spacy_model(model_name: str = "en_core_web_sm", notify: NotifyCallback = None) -> Any:
    """Load the requested spaCy model, downloading it if not already installed."""
    try:
        return spacy.load(model_name)
    except OSError:
        _emit(notify, "info", f"Downloading spaCy model '{model_name}'...")
        subprocess.check_call([sys.executable, "-m", "spacy", "download", model_name])
        return spacy.load(model_name)


def extractive_summary(text: str, num_sentences: int = 5) -> str:
    """Generate a frequency-based extractive summary as a lightweight fallback."""
    try:
        sentences = sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return text

        stop_words = set(stopwords.words("english"))
        words = word_tokenize(text.lower())

        word_freq: dict[str, float] = {}
        for word in words:
            if word.isalnum() and word not in stop_words:
                word_freq[word] = word_freq.get(word, 0) + 1

        max_freq = max(word_freq.values()) if word_freq else 1
        for word in word_freq:
            word_freq[word] /= max_freq

        sentence_scores: dict[str, float] = {}
        for sent in sentences:
            for word in word_tokenize(sent.lower()):
                if word in word_freq:
                    sentence_scores[sent] = sentence_scores.get(sent, 0.0) + word_freq[word]

        summary_sentences = heapq.nlargest(
            num_sentences, sentence_scores, key=sentence_scores.get
        )
        summary_sentences.sort(key=sentences.index)
        return " ".join(summary_sentences)
    except Exception:
        return text[:800] + ("..." if len(text) > 800 else "")


def extract_key_topics(text: str) -> list[str]:
    """Extract top recurring non-stopword discussion topics from the transcript."""
    try:
        stop_words = set(stopwords.words("english"))
        stop_words.update(["um", "uh", "like", "know", "actually", "really", "basically"])
        words = word_tokenize(text.lower())
        filtered_words = [
            w for w in words if w.isalpha() and w not in stop_words and len(w) > 3
        ]
        word_freq = Counter(filtered_words)
        return [word for word, freq in word_freq.most_common(12) if freq > 2]
    except Exception:
        return []


def _chunk_sentences(sentences: list[str], chunk_size: int = 800) -> list[str]:
    chunks: list[str] = []
    current_chunk: list[str] = []
    current_length = 0

    for sentence in sentences:
        if current_length + len(sentence) > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_length = len(sentence)
        else:
            current_chunk.append(sentence)
            current_length += len(sentence)

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def create_detailed_summary(text: str, notify: NotifyCallback = None) -> str:
    """Generate a comprehensive summary using BART with an extractive fallback."""
    _emit(notify, "info", "📋 Creating detailed summary...")
    summarizer = None
    try:
        for model_id in ("facebook/bart-large-cnn", "sshleifer/distilbart-cnn-12-6"):
            try:
                summarizer = pipeline(model=model_id, device=-1)
                break
            except Exception:
                continue

        if summarizer is None:
            return "Summary (Extractive): " + extractive_summary(text, num_sentences=6)

        sentences = sent_tokenize(text)
        chunks = _chunk_sentences(sentences, chunk_size=800)

        detailed_summaries: list[str] = []
        for chunk in chunks:
            try:
                max_len = min(400, max(60, len(chunk.split())))
                result = summarizer(
                    chunk, max_length=max_len, min_length=20, do_sample=False
                )
                summary_piece = result[0].get("summary_text") or result[0].get(
                    "generated_text", ""
                )
                detailed_summaries.append(summary_piece.strip())
            except Exception:
                detailed_summaries.append(extractive_summary(chunk, num_sentences=3))

        combined = " ".join(detailed_summaries)
        key_topics = extract_key_topics(text)
        topics_str = ", ".join(key_topics[:6]) if key_topics else "various business topics"
        detailed_final = f"The meeting provided comprehensive coverage of {topics_str}. {combined}"

        return re.sub(r"\s+", " ", detailed_final).strip()
    except Exception:
        return "Summary (Extractive): " + extractive_summary(text, num_sentences=6)
    finally:
        if summarizer is not None:
            del summarizer
        gc.collect()


def extract_takeaways(text: str, notify: NotifyCallback = None) -> list[str]:
    """Extract strategic decisions and key takeaways using Flan-T5 or keyword rules."""
    _emit(notify, "info", "⭐ Extracting takeaways...")
    takeaways: list[str] = []
    summarizer = None
    try:
        for model_id in ("google/flan-t5-base", "google/flan-t5-small"):
            try:
                summarizer = pipeline(model=model_id, device=-1)
                break
            except Exception:
                continue

        if summarizer is not None:
            prompt = (
                "Extract comprehensive key takeaways and strategic decisions from this "
                f"meeting transcript as bullet points:\n\n{text[:2000]}"
            )
            response = summarizer(prompt, max_new_tokens=250)[0]["generated_text"]
            for line in response.split("\n"):
                cleaned = re.sub(r"^[\d+\.\)\-\*•\s]+", "", line).strip()
                if 15 < len(cleaned) < 180:
                    takeaways.append(cleaned)
    except Exception:
        pass
    finally:
        if summarizer is not None:
            del summarizer
        gc.collect()

    if len(takeaways) < 3:
        sentences = sent_tokenize(text)
        keywords = ["decided", "agreed", "will", "should", "action", "important", "deadline"]
        for sent in sentences:
            if any(k in sent.lower() for k in keywords) and 30 < len(sent) < 200:
                takeaways.append(sent.strip())

    return list(dict.fromkeys(takeaways))[:10]


def extract_tasks(text: str, nlp: Any, notify: NotifyCallback = None) -> list[dict[str, str]]:
    """Extract person-attributed action items using spaCy NER and task patterns."""
    _emit(notify, "info", "📌 Extracting task assignments...")
    tasks: list[dict[str, str]] = []
    seen_tasks: set[tuple[str, str]] = set()
    doc = nlp(text[:5000])

    patterns = [
        r"(?:will|should|must|needs? to|assigned to)\s+(.+?)(?=\.|$)",
        r"(?:action item|todo):\s*(.+?)(?=\.|$)",
    ]

    for sent in doc.sents:
        people = [
            ent.text.strip().title()
            for ent in sent.ents
            if ent.label_ == "PERSON" and len(ent.text.strip()) > 2
        ]
        if not people:
            continue

        task_description = ""
        for pattern in patterns:
            match = re.search(pattern, sent.text, re.IGNORECASE)
            if match:
                task_description = match.group(1).strip()
                break

        if task_description:
            for person in people:
                key = (person.lower(), task_description.lower()[:50])
                if key not in seen_tasks:
                    tasks.append(
                        {
                            "Name": person,
                            "Task": task_description[:100],
                            "Due": "Not specified",
                        }
                    )
                    seen_tasks.add(key)

    return tasks[:10]
