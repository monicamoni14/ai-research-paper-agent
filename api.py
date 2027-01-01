from pydantic import BaseModel, Field
from typing import Optional

from rag_pipeline import generate_rag_answer
import json
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import chromadb

from fastapi import FastAPI, File, HTTPException, UploadFile

from pdf_reader import extract_text_from_pdf
from text_processor import clean_text, split_text_into_chunks
from embedding_generator import load_embedding_model, generate_embeddings
from vector_database import get_collection, store_chunks


app = FastAPI(
    title="AI Research Paper-to-Experiment Agent",
    description="API for analyzing research papers and generating experiments.",
    version="1.0.0"
)
class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    source_file: Optional[str] = None

PROJECT_ROOT = Path(__file__).resolve().parent

UPLOAD_DIR = PROJECT_ROOT / "uploads"
PROCESSED_DIR = PROJECT_ROOT / "processed"
CHROMA_DB_PATH = PROJECT_ROOT / "chroma_db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024


@lru_cache(maxsize=1)
def get_embedding_model():
    print("Loading embedding model...")
    return load_embedding_model()


@app.get("/")
def home():
    return {
        "message": "AI Research Paper-to-Experiment Agent API is running!",
        "status": "success"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.post("/upload-paper")
async def upload_paper(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail="Invalid file content type."
        )

    file_content = bytearray()

    try:
        while True:
            chunk = await file.read(1024 * 1024)

            if not chunk:
                break

            file_content.extend(chunk)

            if len(file_content) > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="Maximum PDF size is 10 MB."
                )
    finally:
        await file.close()

    if not file_content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file signature."
        )

    saved_filename = f"{uuid4().hex}.pdf"
    file_path = UPLOAD_DIR / saved_filename

    try:
        file_path.write_bytes(file_content)
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to save uploaded PDF."
        ) from error

    return {
        "message": "Research paper uploaded successfully!",
        "original_filename": Path(file.filename).name,
        "saved_filename": saved_filename,
        "file_size_bytes": len(file_content),
        "status": "success"
    }


@app.post("/extract-text")
def extract_pdf_text(saved_filename: str):

    if (
        not saved_filename
        or Path(saved_filename).name != saved_filename
        or Path(saved_filename).suffix.lower() != ".pdf"
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF filename."
        )

    pdf_path = UPLOAD_DIR / saved_filename

    if not pdf_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Uploaded PDF not found."
        )

    try:
        extracted_text = extract_text_from_pdf(pdf_path)

        return {
            "message": "PDF text extracted successfully!",
            "filename": saved_filename,
            "total_characters": len(extracted_text),
            "extracted_text": extracted_text,
            "status": "success"
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to read the PDF."
        ) from error


@app.post("/process-paper")
def process_paper(
    saved_filename: str,
    chunk_size: int = 1500,
    overlap: int = 200
):

    if (
        not saved_filename
        or Path(saved_filename).name != saved_filename
        or Path(saved_filename).suffix.lower() != ".pdf"
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF filename."
        )

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="Invalid chunk size or overlap."
        )

    pdf_path = UPLOAD_DIR / saved_filename

    if not pdf_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Uploaded PDF not found."
        )

    try:
        extracted_text = extract_text_from_pdf(pdf_path)
        cleaned_text = clean_text(extracted_text)

        chunks = split_text_into_chunks(
            cleaned_text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        if not chunks:
            raise ValueError("No text chunks were generated.")

        processed_filename = f"{pdf_path.stem}_chunks.json"
        processed_path = PROCESSED_DIR / processed_filename

        processed_data = {
            "source_file": saved_filename,
            "total_characters": len(cleaned_text),
            "chunk_size": chunk_size,
            "overlap": overlap,
            "total_chunks": len(chunks),
            "chunks": chunks
        }

        processed_path.write_text(
            json.dumps(processed_data, indent=4, ensure_ascii=False),
            encoding="utf-8"
        )

        return {
            "message": "Research paper processed successfully!",
            "source_file": saved_filename,
            "processed_file": processed_filename,
            "total_characters": len(cleaned_text),
            "total_chunks": len(chunks),
            "chunk_size": chunk_size,
            "overlap": overlap,
            "status": "success"
        }

    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to process the research paper."
        ) from error


@app.post("/index-paper")
def index_paper(saved_filename: str):

    if (
        not saved_filename
        or Path(saved_filename).name != saved_filename
        or Path(saved_filename).suffix.lower() != ".pdf"
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF filename."
        )

    pdf_path = UPLOAD_DIR / saved_filename

    if not pdf_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Uploaded PDF not found."
        )

    processed_filename = f"{pdf_path.stem}_chunks.json"
    processed_path = PROCESSED_DIR / processed_filename

    if not processed_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Processed chunks not found. Run /process-paper first."
        )

    try:
        processed_data = json.loads(
            processed_path.read_text(encoding="utf-8")
        )

        chunks = processed_data["chunks"]

        if not isinstance(chunks, list) or not chunks:
            raise ValueError("No valid chunks found.")

        model = get_embedding_model()

        embeddings = generate_embeddings(chunks, model)

        client = chromadb.PersistentClient(
            path=str(CHROMA_DB_PATH)
        )

        collection = get_collection(client)

        total_documents = store_chunks(
            collection,
            chunks,
            embeddings,
            saved_filename
        )

        return {
            "message": "Research paper indexed successfully!",
            "source_file": saved_filename,
            "total_chunks": len(chunks),
            "embedding_dimensions": int(embeddings.shape[1]),
            "total_documents_in_collection": total_documents,
            "status": "success"
        }

    except (KeyError, TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid processed paper data: {error}"
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="An error occurred while indexing the research paper."
        ) from error

@app.post("/ask-question")
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if request.source_file:

        if (
            Path(request.source_file).name != request.source_file
            or Path(request.source_file).suffix.lower() != ".pdf"
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid research paper filename."
            )

        if not (UPLOAD_DIR / request.source_file).is_file():
            raise HTTPException(
                status_code=404,
                detail="Research paper not found."
            )

    try:
        client = chromadb.PersistentClient(
            path=str(CHROMA_DB_PATH)
        )

        collection = get_collection(client)

        if collection.count() == 0:
            raise HTTPException(
                status_code=404,
                detail="No indexed research papers available."
            )

        model = get_embedding_model()

        result = generate_rag_answer(
            collection=collection,
            model=model,
            user_question=question,
            source_filter=request.source_file
        )

        return {
            "message": "Question answered successfully!",
            "question": question,
            "answer": result["answer"],
            "retrieved_chunks": result["retrieved_chunks"],
            "status": "success"
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to generate an answer."
        ) from error    