
from app.document_processor import process_document
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma

from app.embeddings import get_embedding_model


# Persistent database location
CHROMA_DB_PATH = Path("data/chroma_db")

# Default collection name
COLLECTION_NAME = "medidoc_knowledge"


def get_vector_store(
    collection_name: str = COLLECTION_NAME
) -> Chroma:

    # Create the embedding model
    embedding_model = get_embedding_model()

    # Create or load the persistent ChromaDB collection
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DB_PATH),
        collection_metadata={"hnsw:space": "cosine"}
    )

    return vector_store


def add_documents(
    documents: list[Document],
    collection_name: str = COLLECTION_NAME
) -> list[str]:

    if not documents:
        raise ValueError("No documents provided for storage.")

    # Connect to ChromaDB
    vector_store = get_vector_store(collection_name)

    # Store document chunks and their embeddings
    document_ids = vector_store.add_documents(documents)

    return document_ids


def search_documents(
    query: str,
    session_id: str,
    k: int = 4,
    collection_name: str = COLLECTION_NAME
) -> list[Document]:

    # Validate the search query
    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    # Validate the session ID
    if not session_id.strip():
        raise ValueError("Session ID cannot be empty.")

    # Connect to ChromaDB
    vector_store = get_vector_store(collection_name)

    # Search only documents belonging to this session
    results = vector_store.similarity_search(
        query,
        k=k,
        filter={"session_id": session_id}
    )

    return results



def search_documents_with_scores(
    query: str,
    session_id: str,
    k: int = 4,
    collection_name: str = COLLECTION_NAME
) -> list[tuple[Document, float]]:

    # Validate the search query
    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    # Validate the session ID
    if not session_id.strip():
        raise ValueError("Session ID cannot be empty.")

    # Connect to ChromaDB
    vector_store = get_vector_store(collection_name)

    # Retrieve documents with their cosine distances
    results = vector_store.similarity_search_with_score(
        query,
        k=k,
        filter={"session_id": session_id}
    )

    # Convert cosine distance into a relevance score
    scored_results = [
        (document, 1.0 - distance)
        for document, distance in results
    ]

    return scored_results


def ingest_document(
    file_path: str,
    session_id: str,
    collection_name: str = COLLECTION_NAME,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list[str]:

    # Process the document into session-tagged chunks
    chunks = process_document(
        file_path=file_path,
        session_id=session_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    # Store the processed chunks in ChromaDB
    document_ids = add_documents(
        documents=chunks,
        collection_name=collection_name
    )

    return document_ids
