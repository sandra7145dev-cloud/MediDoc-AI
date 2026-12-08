
from langchain_core.documents import Document

from app.vector_store import add_documents, search_documents


TEST_COLLECTION = "medidoc_session_test"


# Create documents belonging to two different sessions
documents = [
    Document(
        page_content="Diabetes affects how the body regulates blood glucose.",
        metadata={
            "source": "diabetes.txt",
            "session_id": "session_A"
        }
    ),
    Document(
        page_content="Insulin helps regulate blood glucose levels.",
        metadata={
            "source": "diabetes.txt",
            "session_id": "session_A"
        }
    ),
    Document(
        page_content="The heart pumps blood throughout the body.",
        metadata={
            "source": "heart.txt",
            "session_id": "session_B"
        }
    )
]


# Store the documents in the test collection
add_documents(
    documents,
    collection_name=TEST_COLLECTION
)


# Search using Session A
results_A = search_documents(
    query="What helps regulate blood sugar?",
    session_id="session_A",
    collection_name=TEST_COLLECTION
)


# Search using Session B
results_B = search_documents(
    query="What does the heart do?",
    session_id="session_B",
    collection_name=TEST_COLLECTION
)


# Display the results
print("\n--- SESSION A RESULTS ---")

for result in results_A:
    print(result.page_content)
    print("Session:", result.metadata["session_id"])


print("\n--- SESSION B RESULTS ---")

for result in results_B:
    print(result.page_content)
    print("Session:", result.metadata["session_id"])


# Verify session isolation
assert all(
    result.metadata["session_id"] == "session_A"
    for result in results_A
)

assert all(
    result.metadata["session_id"] == "session_B"
    for result in results_B
)

print("\nSUCCESS: Session isolation test passed!")
