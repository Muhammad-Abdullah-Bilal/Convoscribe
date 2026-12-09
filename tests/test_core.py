"""Unit tests for Convoscribe core utilities (no heavy model downloads required)."""

import unittest
from docx import Document

from convoscribe.analysis import extract_key_topics, extract_tasks, extractive_summary
from convoscribe.export import build_meeting_minutes_docx
from convoscribe.transcription import clean_transcript_repetitions


class _FakeEntity:
    def __init__(self, text: str, label_: str) -> None:
        self.text = text
        self.label_ = label_


class _FakeSentence:
    def __init__(self, text: str, ents: list[_FakeEntity]) -> None:
        self.text = text
        self.ents = ents


class _FakeDoc:
    def __init__(self, sents: list[_FakeSentence]) -> None:
        self.sents = sents


class TestConvoscribeCore(unittest.TestCase):
    def test_clean_transcript_repetitions_deduplicates_similar_sentences(self) -> None:
        raw = (
            "We need to finalize the quarterly budget by Friday. "
            "We need to finalize the quarterly budget by Friday. "
            "Alice will share the spreadsheet after the call."
        )
        cleaned = clean_transcript_repetitions(raw)
        self.assertEqual(cleaned.count("quarterly budget"), 1)
        self.assertIn("Alice will share the spreadsheet after the call.", cleaned)

    def test_extractive_summary_respects_sentence_limit(self) -> None:
        text = (
            "Project alpha kicks off next Monday with all engineering leads. "
            "Budget approval is scheduled for Tuesday morning. "
            "Marketing will prepare the launch announcement by Wednesday. "
            "Design reviews happen every Thursday afternoon. "
            "Final deployment checklist will be signed on Friday."
        )
        summary = extractive_summary(text, num_sentences=2)
        self.assertTrue(len(summary) > 0)
        self.assertLess(len(summary), len(text))

    def test_extract_key_topics_returns_frequent_terms(self) -> None:
        text = (
            "roadmap roadmap roadmap budget budget budget "
            "engineering engineering engineering release"
        )
        topics = extract_key_topics(text)
        self.assertIn("roadmap", topics)
        self.assertIn("budget", topics)
        self.assertNotIn("release", topics)

    def test_extract_tasks_parses_person_and_action(self) -> None:
        fake_nlp = lambda _text: _FakeDoc(
            [
                _FakeSentence(
                    "Sarah will prepare the client presentation deck.",
                    [_FakeEntity("Sarah", "PERSON")],
                ),
                _FakeSentence(
                    "The weather looks nice today.",
                    [],
                ),
            ]
        )
        tasks = extract_tasks("dummy transcript", fake_nlp)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["Name"], "Sarah")
        self.assertIn("prepare the client presentation deck", tasks[0]["Task"])

    def test_build_meeting_minutes_docx_creates_valid_document(self) -> None:
        buf = build_meeting_minutes_docx(
            summary="Quarterly planning sync.",
            takeaways=["Ship v1 by Friday."],
            tasks=[{"Name": "Alice", "Task": "Publish release notes"}],
            transcript="Alice will publish release notes.",
        )
        doc = Document(buf)
        full_text = "\n".join(p.text for p in doc.paragraphs)
        self.assertIn("Meeting Minutes", full_text)
        self.assertIn("Quarterly planning sync.", full_text)
        self.assertIn("Ship v1 by Friday.", full_text)
        self.assertEqual(len(doc.tables), 1)
        self.assertEqual(doc.tables[0].rows[1].cells[0].text, "Alice")


if __name__ == "__main__":
    unittest.main()
