"""Streamlit entrypoint for Convoscribe: Enhanced Meeting Minutes Generator."""

from __future__ import annotations

import os
import tempfile

import streamlit as st

from convoscribe import (
    build_meeting_minutes_docx,
    configure_ffmpeg,
    create_detailed_summary,
    extract_takeaways,
    extract_tasks,
    initialize_nltk,
    load_spacy_model,
    optimize_audio,
    transcribe_audio,
)


def _streamlit_notify(level: str, message: str) -> None:
    """Route package progress messages to the corresponding Streamlit UI widget."""
    handler = getattr(st, level, st.write)
    handler(message)


def _rerun_app() -> None:
    """Trigger a Streamlit rerun across modern and legacy Streamlit versions."""
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


def _init_session_state() -> None:
    defaults = {
        "processed": False,
        "transcript": "",
        "summary": "",
        "takeaways": [],
        "tasks": [],
        "current_file": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _run_analysis(transcript: str, nlp: object) -> None:
    st.session_state.summary = create_detailed_summary(
        transcript, notify=_streamlit_notify
    )
    st.session_state.takeaways = extract_takeaways(
        transcript, notify=_streamlit_notify
    )
    st.session_state.tasks = extract_tasks(
        transcript, nlp, notify=_streamlit_notify
    )


def main() -> None:
    st.set_page_config(
        page_title="Convoscribe | Meeting Minutes",
        layout="wide",
        page_icon="🎙️",
    )
    st.title("🎙️ Convoscribe: Meeting Minutes Generator")
    st.markdown(
        "Transform your meeting recordings into professional summaries and action items."
    )

    if not configure_ffmpeg():
        st.warning(
            "⚠️ FFmpeg not found. Audio processing (MP3/M4A) might fail. "
            "Please ensure FFmpeg is installed."
        )

    initialize_nltk(notify=_streamlit_notify)
    nlp = load_spacy_model(notify=_streamlit_notify)
    _init_session_state()

    uploaded_file = st.file_uploader(
        "📁 Upload meeting audio/video:",
        type=["mp3", "wav", "m4a", "ogg", "mp4"],
    )

    if uploaded_file:
        if st.session_state.current_file != uploaded_file.name:
            st.session_state.current_file = uploaded_file.name
            st.session_state.processed = False

        st.success(f"Uploaded: {uploaded_file.name}")

        if not st.session_state.processed and st.button("🚀 Process Meeting"):
            with tempfile.TemporaryDirectory() as tmp_dir:
                safe_name = os.path.basename(uploaded_file.name)
                input_path = os.path.join(tmp_dir, safe_name)
                with open(input_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                processed_audio = optimize_audio(
                    input_path, output_dir=tmp_dir, notify=_streamlit_notify
                )
                transcript, _ = transcribe_audio(
                    processed_audio, notify=_streamlit_notify
                )

            if len(transcript) > 100:
                st.session_state.transcript = transcript
                _run_analysis(transcript, nlp)
                st.session_state.processed = True
                _rerun_app()
            else:
                st.warning(
                    "The generated transcript was too short to summarize. "
                    "Please check the audio recording and try again."
                )

        if st.session_state.processed:
            if st.button("🔄 Re-Process Meeting"):
                st.session_state.processed = False
                _rerun_app()

            st.divider()
            st.header("📊 Analysis Results")

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📝 Transcript")
                st.text_area(
                    "Transcript Content",
                    key="transcript",
                    height=400,
                    label_visibility="collapsed",
                )

                if st.button("🔄 Update Analysis from Edited Transcript"):
                    _run_analysis(st.session_state.transcript, nlp)
                    _rerun_app()

            with col2:
                st.subheader("📋 Summary")
                st.write(st.session_state.summary)

            st.divider()
            st.subheader("⭐ Key Takeaways")
            if st.session_state.takeaways:
                for takeaway in st.session_state.takeaways:
                    st.markdown(f"- {takeaway}")
            else:
                st.info("No key takeaways extracted.")

            st.divider()
            st.subheader("📌 Action Items")
            if st.session_state.tasks:
                # Render as Markdown table to avoid Streamlit DataFrame frontend issues.
                md_table = "| Person | Task |\n|---|---|\n"
                for task in st.session_state.tasks:
                    name = str(task.get("Name", "Unknown")).replace("|", "-")
                    desc = str(task.get("Task", "")).replace("|", "-")
                    md_table += f"| **{name}** | {desc} |\n"
                st.markdown(md_table)
            else:
                st.info("No clear tasks detected.")

            st.divider()
            st.subheader("📄 Export Results")
            docx_buffer = build_meeting_minutes_docx(
                summary=st.session_state.summary,
                takeaways=st.session_state.takeaways,
                tasks=st.session_state.tasks,
                transcript=st.session_state.transcript,
            )

            st.download_button(
                label="Download .docx",
                data=docx_buffer.getvalue(),
                file_name="Meeting_Minutes.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )


if __name__ == "__main__":
    main()
