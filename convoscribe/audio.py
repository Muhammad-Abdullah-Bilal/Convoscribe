"""Audio configuration and pre-processing utilities."""

from __future__ import annotations

import glob
import os
import shutil
import tempfile
from typing import Callable, Optional

from pydub import AudioSegment

NotifyCallback = Optional[Callable[[str, str], None]]


def _emit(notify: NotifyCallback, level: str, message: str) -> None:
    if notify is not None:
        notify(level, message)


def configure_ffmpeg() -> bool:
    """Locate FFmpeg on PATH or common Windows install locations and configure pydub."""
    if shutil.which("ffmpeg"):
        return True

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    user_profile = os.environ.get("USERPROFILE", "")

    common_paths = [
        os.path.join(
            local_app_data,
            "Microsoft",
            "WinGet",
            "Packages",
            "Gyan.FFmpeg_Microsoft.Winget.Source_8.1.1",
            "ffmpeg-8.1.1-full_build",
            "bin",
            "ffmpeg.exe",
        ),
        os.path.join(user_profile, "ffmpeg", "bin", "ffmpeg.exe"),
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ]

    # Also probe any WinGet FFmpeg package version if installed.
    winget_glob = os.path.join(
        local_app_data, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "*", "bin", "ffmpeg.exe"
    )
    common_paths.extend(glob.glob(winget_glob))

    for path in common_paths:
        if path and os.path.exists(path):
            AudioSegment.converter = path
            return True

    return False


def optimize_audio(
    input_file: str,
    output_dir: Optional[str] = None,
    notify: NotifyCallback = None,
) -> str:
    """Normalize, convert to 16kHz mono, and enhance audio for Whisper transcription."""
    target_dir = output_dir or tempfile.gettempdir()
    os.makedirs(target_dir, exist_ok=True)

    _emit(notify, "info", "🔧 Advanced audio optimization for clarity...")
    try:
        audio = AudioSegment.from_file(input_file)

        if audio.channels > 1:
            audio = audio.set_channels(1)
            _emit(notify, "write", "   ✓ Converted to mono")

        audio = audio.set_frame_rate(16000)

        normalized_audio = audio.normalize()
        compressed_audio = normalized_audio.compress_dynamic_range(threshold=-20.0, ratio=2.0)
        enhanced_audio = compressed_audio + 2

        if enhanced_audio.max_possible_amplitude > 0:
            if enhanced_audio.max < enhanced_audio.max_possible_amplitude * 0.1:
                enhanced_audio = enhanced_audio + 6
            elif enhanced_audio.max > enhanced_audio.max_possible_amplitude * 0.9:
                enhanced_audio = enhanced_audio - 3

        processed_file = os.path.join(target_dir, "enhanced_audio.wav")
        enhanced_audio.export(processed_file, format="wav", parameters=["-ac", "1", "-ar", "16000"])

        _emit(notify, "success", "   ✅ Advanced audio optimization completed")
        _emit(
            notify,
            "write",
            f"   📊 Audio info: {len(enhanced_audio) / 1000:.1f}s duration, 16kHz mono",
        )
        return processed_file

    except Exception as exc:
        _emit(notify, "warning", f"   ⚠️ Advanced optimization failed: {exc}")
        _emit(notify, "info", "   🔄 Using basic optimization...")
        try:
            audio = AudioSegment.from_file(input_file)
            if audio.channels > 1:
                audio = audio.set_channels(1)
            audio = audio.set_frame_rate(16000)
            basic_file = os.path.join(target_dir, "basic_audio.wav")
            audio.export(basic_file, format="wav")
            return basic_file
        except Exception as fallback_exc:
            _emit(notify, "error", f"   ❌ Basic optimization failed: {fallback_exc}")
            return input_file
