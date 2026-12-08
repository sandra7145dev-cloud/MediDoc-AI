
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)


# Supported document formats
SUPPORTED_EXTENSIONS = [".pdf", ".txt", ".docx"]


def load_document(file_path: str) -> list[Document]:

    # Convert the file path into a Path object
    path = Path(file_path)

    # Check whether the file exists
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Identify the file extension
    extension = path.suffix.lower()

    # Check whether the format is supported
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    # Load PDF documents
    if extension == ".pdf":
        documents = PyPDFLoader(str(path)).load()

    # Load TXT documents
    elif extension == ".txt":
        documents = TextLoader(
            str(path),
            encoding="utf-8",
            autodetect_encoding=True
        ).load()

    # Load DOCX documents
    elif extension == ".docx":
        documents = Docx2txtLoader(str(path)).load()

    # Add source information to document metadata
    for document in documents:

        document.metadata["source"] = path.name
        document.metadata["file_type"] = extension.lstrip(".")

        # PDF loader uses zero-based page numbering.
        # Convert it to normal page numbering (starting at 1).
        if extension == ".pdf":
            page_index = document.metadata.get("page")

            if isinstance(page_index, int):
                document.metadata["page"] = page_index + 1

    return documents



def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list[Document]:

    # Validate chunking configuration
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative and smaller than chunk size."
        )

    # Create the text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", " ", ""]
    )

    # Split documents while preserving metadata
    chunks = text_splitter.split_documents(documents)

    return chunks


def process_document(
    file_path: str,
    session_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list[Document]:

    # Validate the session ID
    if not session_id.strip():
        raise ValueError("Session ID cannot be empty.")

    # Step 1: Load the document
    documents = load_document(file_path)

    # Step 2: Split the document into chunks
    chunks = split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    # Step 3: Attach the session ID to every chunk
    for chunk in chunks:
        chunk.metadata["session_id"] = session_id

    return chunks

