import subprocess
import os
import tempfile
from fastapi import HTTPException
from openai import OpenAI
import mimetypes
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SpeechProcessor:
    def __init__(self):
        self.client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=os.environ.get("GROQ_API_KEY") or ""
        )
        if not self.client.api_key:
            raise RuntimeError("GROQ_API_KEY environment variable is not set")

    def transcribe(self, audio_path: str) -> str:
        if not os.path.exists(audio_path):
            raise HTTPException(status_code=500, detail=f"Audio file not found: {audio_path}")

        logger.info(f"Transcribing audio file: {audio_path}, size: {os.path.getsize(audio_path)} bytes")

        # Check if file is in supported format
        mime_type, _ = mimetypes.guess_type(audio_path)
        supported_formats = ["audio/mpeg", "audio/wav", "audio/mp4", "audio/ogg"]
        tmp_dir = None
        converted_path = audio_path  # Default to original file

        ffmpeg_path = r"C:\Users\Nimantha_200017\Downloads\ffmpeg-7.1.1-essentials_build\ffmpeg-7.1.1-essentials_build\bin\ffmpeg.exe"

        # Verify FFmpeg path exists
        if not os.path.exists(ffmpeg_path):
            raise HTTPException(status_code=500, detail=f"FFmpeg executable not found at {ffmpeg_path}")

        if mime_type not in supported_formats:
            tmp_dir = tempfile.mkdtemp()
            converted_path = os.path.join(tmp_dir, "converted.mp3")
            try:
                # Convert audio file
                result = subprocess.run(
                    [ffmpeg_path, "-y", "-i", audio_path, converted_path],
                    check=True,
                    capture_output=True,
                    text=True
                )
                logger.info(f"FFmpeg conversion successful: {converted_path}")
            except subprocess.CalledProcessError as e:
                raise HTTPException(status_code=500, detail=f"FFmpeg conversion failed: {e.stderr}")
            except FileNotFoundError:
                raise HTTPException(status_code=500, detail=f"FFmpeg not found at {ffmpeg_path}")

        try:
            with open(converted_path, "rb") as audio_file:
                response = self.client.audio.transcriptions.create(
                    model="whisper-large-v3",
                    file=audio_file
                )
            return response.text
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
        finally:
            if converted_path != audio_path and os.path.exists(converted_path):
                os.unlink(converted_path)
            if tmp_dir and os.path.exists(tmp_dir):
                os.rmdir(tmp_dir)