"""Microsoft Word (.docx) export builder for Convoscribe meeting minutes."""

from __future__ import annotations

from io import BytesIO
from typing import Mapping, Sequence

from docx import Document


def build_meeting_minutes_docx(
    summary: str,
    takeaways: Sequence[str],
    tasks: Sequence[Mapping[str, str]],
    transcript: str,
) -> BytesIO:
    """Create a formatted Word document containing summary, takeaways, tasks, and transcript."""
    doc = Document()
    doc.add_heading("Meeting Minutes", 0)

    doc.add_heading("Summary", level=1)
    doc.add_paragraph(summary or "No summary generated.")

    doc.add_heading("Takeaways", level=1)
    if takeaways:
        for takeaway in takeaways:
            doc.add_paragraph(takeaway, style="List Bullet")
    else:
        doc.add_paragraph("No key takeaways extracted.")

    doc.add_heading("Action Items", level=1)
    if tasks:
        table = doc.add_table(rows=1, cols=2)
        table.style = "Table Grid"
        table.rows[0].cells[0].text = "Person"
        table.rows[0].cells[1].text = "Task"
        for task in tasks:
            row = table.add_row().cells
            row[0].text = str(task.get("Name", "Unknown"))
            row[1].text = str(task.get("Task", ""))
    else:
        doc.add_paragraph("No action items detected.")

    doc.add_heading("Full Transcript", level=1)
    doc.add_paragraph(transcript or "")

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer
