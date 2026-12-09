
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4
import shutil

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel

from app.memory import (
    initialize_database,
    create_session,
    save_message,
    get_chat_history,
    clear_chat_history
)
from app.graph import medidoc_graph
from app.vector_store import ingest_document, COLLECTION_NAME

BASE_DIR = Path(__file__).resolve().parent.parent

FRONTEND_DIR = BASE_DIR / "frontend"
STATIC_DIR = FRONTEND_DIR / "static"

UPLOAD_DIR = Path("data/uploads")
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB
class ChatRequest(BaseModel):
    session_id: str
    question: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield
    print("MediDoc AI backend shutting down.")


app = FastAPI(
    title="MediDoc AI",
    description="Clinical Knowledge and Document Intelligence Assistant",
    version="1.0.0",
    lifespan=lifespan
)

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "MediDoc AI",
        "message": "The application is running smoothly."
    }


@app.post("/upload")
def upload_document(
    file: UploadFile = File(...),
    session_id: str = Form(...)
):
    # Validate the session ID.
    if not session_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Session ID cannot be empty."
        )

    if len(session_id) > 100:
        raise HTTPException(
            status_code=400,
            detail="Session ID is too long."
        )

    # Get the original filename safely.
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is missing."
        )

    filename = Path(file.filename).name
    extension = Path(filename).suffix.lower()

    # Validate the document format.
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, TXT, and DOCX files are supported."
        )

    # Read the uploaded file and check its size.
    content = file.file.read(MAX_UPLOAD_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size cannot exceed 10 MB."
        )

    # Create a unique folder to prevent filename conflicts.
    upload_folder = UPLOAD_DIR / uuid4().hex
    upload_folder.mkdir(parents=True, exist_ok=True)

    saved_path = upload_folder / filename

    try:
        # Save the uploaded document.
        saved_path.write_bytes(content)

        # Create the conversation session if needed.
        create_session(session_id)

        # Extract, split, embed, and store document chunks.
        document_ids = ingest_document(
            file_path=str(saved_path),
            session_id=session_id,
            collection_name=COLLECTION_NAME
        )

        return {
            "message": "Document uploaded and processed successfully.",
            "filename": filename,
            "session_id": session_id,
            "chunks_created": len(document_ids)
        }

    except Exception:
        # Remove the saved upload if processing fails.
        shutil.rmtree(upload_folder, ignore_errors=True)

        raise HTTPException(
            status_code=500,
            detail="Document processing failed. Check the backend logs."
        )


@app.post("/chat")
def chat(request: ChatRequest):

    # Validate the session ID.
    if not request.session_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Session ID cannot be empty."
        )

    if len(request.session_id) > 100:
        raise HTTPException(
            status_code=400,
            detail="Session ID is too long."
        )

    # Validate the question.
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        # Create the session if it does not exist.
        create_session(request.session_id)

        # Run the LangGraph workflow.
        result = medidoc_graph.invoke({
            "question": request.question.strip(),
            "session_id": request.session_id,
            "collection_name": COLLECTION_NAME
        })

        # Save the conversation after graph execution.
        save_message(
            request.session_id,
            "user",
            request.question.strip()
        )

        save_message(
            request.session_id,
            "assistant",
            result["answer"]
        )

        return {
            "session_id": request.session_id,
            "question": request.question,
            "rewritten_question": result["rewritten_question"],
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_chunks": result["retrieved_chunks"]
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Chat processing failed. Check the backend logs."
        )


@app.get("/history/{session_id}")
def get_history(session_id: str):

    if not session_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Session ID cannot be empty."
        )

    if len(session_id) > 100:
        raise HTTPException(
            status_code=400,
            detail="Session ID is too long."
        )

    history = get_chat_history(
        session_id=session_id,
        limit=100
    )

    return {
        "session_id": session_id,
        "total_messages": len(history),
        "history": history
    }

@app.post("/reset")
def reset_chat(session_id: str = Form(...)):

    if not session_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Session ID cannot be empty."
        )

    if len(session_id) > 100:
        raise HTTPException(
            status_code=400,
            detail="Session ID is too long."
        )

    clear_chat_history(session_id)

    return {
        "message": "Chat history cleared successfully.",
        "session_id": session_id
    }
