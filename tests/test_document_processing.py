
from app.document_processor import process_document


# Process the sample diabetes document
chunks = process_document(
    file_path="data/uploads/test_diabetes.txt",
    session_id="session_A"
)


# Display the results
print("Total chunks created:", len(chunks))

print("\nFirst chunk content:")
print(chunks[0].page_content)

print("\nFirst chunk metadata:")
print(chunks[0].metadata)


# Verify that every chunk has the correct session ID
assert len(chunks) > 0

assert all(
    chunk.metadata["session_id"] == "session_A"
    for chunk in chunks
)

print("\nSUCCESS: Document processing and session tagging passed!")
