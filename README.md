# 🎙️ Convoscribe: Enhanced Meeting Minutes Generator

Convoscribe is an AI-driven Streamlit application that transforms meeting audio and video recordings into structured, editable documentation—complete with cleaned transcripts, abstractive summaries, strategic takeaways, person-attributed action items, and downloadable Microsoft Word (`.docx`) meeting minutes.

## ✨ Features

- **Audio Optimization**: Automatically converts uploaded recordings to 16 kHz mono WAV, applies dynamic range compression and volume normalization, and handles FFmpeg path discovery (including Windows WinGet installs).
- **High-Accuracy Transcription**: Uses OpenAI Whisper (`base` model) with repetition and hallucination filtering (`clean_transcript_repetitions`).
- **AI-Powered Summarization**: Generates detailed summaries via Hugging Face Transformers (`facebook/bart-large-cnn` with `sshleifer/distilbart-cnn-12-6` and NLTK extractive fallbacks).
- **Strategic Takeaways**: Extracts key decisions and takeaways using `google/flan-t5-base` (with `google/flan-t5-small` and keyword fallbacks).
- **Automated Action Item Extraction**: Identifies tasks and assigns owners using spaCy Named Entity Recognition (`en_core_web_sm`) and pattern matching.
- **Interactive Editing & Re-Analysis**: Edit the generated transcript directly in the dashboard and re-run analysis without re-transcribing the audio.
- **Professional Export**: Export the summary, takeaways, action items table, and full transcript as a formatted `Meeting_Minutes.docx` file.

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Transcription**: OpenAI Whisper, PyTorch
- **Summarization & Takeaways**: Hugging Face Transformers (`BART`, `Flan-T5`)
- **NLP**: spaCy (`en_core_web_sm`), NLTK
- **Audio Processing**: PyDub, FFmpeg
- **Document Export**: `python-docx`

## 📂 Project Structure

```text
Convoscribe/
├── app.py                      # Streamlit UI and application entrypoint
├── convoscribe/                # Core application package
│   ├── __init__.py             # Public package exports
│   ├── audio.py                # FFmpeg discovery & audio normalization/compression
│   ├── transcription.py        # Whisper transcription & repetition cleanup
│   ├── analysis.py             # Summarization, key topics, takeaways, & task extraction
│   └── export.py               # Formatted .docx meeting minutes generator
├── tests/
│   └── test_core.py            # Unit tests for core text, task, and DOCX utilities
├── requirements.txt            # Python dependencies
├── .gitignore                  # Excludes venvs, secrets, audio/video files, and outputs
└── README.md                   # Project documentation
```

## 🚀 Getting Started

### Prerequisites

1. **Python 3.8+** (tested with Python 3.12)
2. **FFmpeg** (required by PyDub/Whisper for MP3, M4A, OGG, and MP4 decoding):
   - **Windows (WinGet / Chocolatey)**:
     ```powershell
     winget install Gyan.FFmpeg
     # or
     choco install ffmpeg
     ```
   - **macOS**:
     ```bash
     brew install ffmpeg
     ```
   - **Linux (Debian/Ubuntu)**:
     ```bash
     sudo apt update && sudo apt install ffmpeg
     ```

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Muhammad-Abdullah-Bilal/Convoscribe.git
   cd Convoscribe
   ```

2. **Create and activate a virtual environment**:
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **Windows (CMD)**:
     ```cmd
     python -m venv venv
     venv\Scripts\activate
     ```
   - **macOS / Linux**:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the spaCy language model** (optional—the app also attempts to download it automatically on first run):
   ```bash
   python -m spacy download en_core_web_sm
   ```

### Running the App

Start the Streamlit server from the project root:

```bash
streamlit run app.py
```

## 🧪 Running Tests

Run the unit test suite (covers transcript cleanup, extractive summarization, topic extraction, task parsing, and `.docx` generation without downloading large ML weights):

```bash
python -m unittest discover -s tests -v
```

## 🤖 How It Works

1. **Upload**: Upload an `MP3`, `WAV`, `M4A`, `OGG`, or `MP4` recording through the Streamlit UI. Files are processed inside an isolated temporary directory so your workspace remains clean.
2. **Optimize**: `convoscribe.audio.optimize_audio` converts the recording to 16 kHz mono WAV and applies normalization and dynamic range compression.
3. **Transcribe**: `convoscribe.transcription.transcribe_audio` runs OpenAI Whisper and removes repetitive loops.
4. **Analyze**: `convoscribe.analysis` generates an abstractive summary (`BART`), extracts strategic takeaways (`Flan-T5`), and detects person-assigned tasks (`spaCy`).
5. **Edit & Export**: Review or edit the transcript in-app, re-run analysis if needed, and download `Meeting_Minutes.docx`.

## 🔒 Privacy & Repository Hygiene

- All transcription and NLP processing runs locally using open-source models—no external paid API keys are required.
- `.gitignore` excludes virtual environments (`venv/`), `.env` / secret files, uploaded or processed audio/video files (`*.wav`, `*.ogg`, `*.mp3`, `*.m4a`, `*.mp4`), and generated `.docx` exports so personal recordings and credentials are never committed.

---

Built with ❤️ for productive teams.
