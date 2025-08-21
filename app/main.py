from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil
import tempfile
import os
import mimetypes
import logging
from app.speech import SpeechProcessor
from app.agent import ChatAgent
from app.vision import VisionProcessor
from app.mlflow_utils import log_qa_run

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# CORS configuration
allowed_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:8000",
    "http://localhost:5173",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# Initialize processors
speech = SpeechProcessor()
agent = ChatAgent()
vision = VisionProcessor()

@app.post("/qa")
async def qa(file: UploadFile, question: str = Form(...)):
    # Validate MIME type
    mime_type, _ = mimetypes.guess_type(file.filename)
    allowed_audio = ["audio/mpeg", "audio/wav", "audio/mp4", "audio/ogg"]
    allowed_images = ["image/jpeg", "image/png"]

    # Save file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    logger.info(f"Saved temporary file: {tmp_path}, exists: {os.path.exists(tmp_path)}")

    try:
        if mime_type in allowed_audio:
            try:
                transcript = speech.transcribe(tmp_path)
                answer = agent.ask(question, context=transcript)

                log_qa_run("audio", question, transcript, answer)
                return {"transcript": transcript, "answer": answer}
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")
        elif mime_type in allowed_images:
            try:
                caption = vision.caption(tmp_path)
                answer = agent.ask(question, context=caption)

                log_qa_run("image", question, caption, answer)
                return {"caption": caption, "answer": answer}
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)