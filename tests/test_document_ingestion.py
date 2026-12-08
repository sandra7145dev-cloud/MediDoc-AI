
from app.vector_store import (
    ingest_document,
    search_documents,
    get_vector_store
)


# Test configuration
FILE_PATH = "data/uploads/test_diabetes.txt"
SESSION_ID = "session_C"
TEST_COLLECTION = "medidoc_ingestion_test"


# Step 1: Process and store the document
document_ids = ingest_document(
    file_path=FILE_PATH,
    session_id=SESSION_ID,
    collection_name=TEST_COLLECTION
)

print("Documents stored:", len(document_ids))


# Step 2: Check the ChromaDB collection
db = get_vector_store(TEST_COLLECTION)

print("Total records in ChromaDB:", db._collection.count())


# Step 3: Search using the same session ID
results = search_documents(
    query="What is diabetes?",
    session_id=SESSION_ID,
    collection_name=TEST_COLLECTION
)

print("\nSearch results:")

for result in results:
    print(result.page_content)
    print("Metadata:", result.metadata)


# Step 4: Verify the stored documents
assert len(document_ids) > 0

assert all(
    result.metadata["session_id"] == SESSION_ID
    for result in results
)

print("\nSUCCESS: Document ingestion pipeline passed!")
