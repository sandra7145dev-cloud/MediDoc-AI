
from typing import TypedDict
from langchain_core.documents import Document
from app.rag_pipeline import retrieve_context, generate_answer
from langgraph.graph import StateGraph, START, END



class MediDocState(TypedDict):
    question: str
    session_id: str
    collection_name: str
    retrieved_documents: list[Document]
    answer: str
    sources: list[dict]
    retrieved_chunks: int

# TypedDict	Defines the structure of our state using named fields.
# Document	Represents a document or a retrieved text chunk.
# question	Stores the user's current question.
# session_id	Identifies which user's documents to search.
# collection_name	Specifies which ChromaDB collection to use.
# retrieved_documents	Holds the matching document chunks.
# answer	Holds Groq's generated answer.
# sources	Holds source filenames and page numbers.
# retrieved_chunks	Counts the retrieved relevant chunks.


from app.rag_pipeline import retrieve_context


def retrieve_documents(state: MediDocState):
    """Retrieve relevant document chunks from ChromaDB."""

    documents = retrieve_context(
        question=state["question"],
        session_id=state["session_id"],
        collection_name=state["collection_name"]
    )

    return {
        "retrieved_documents": documents
    }



def validate_context(state: MediDocState):
    """Check whether relevant document chunks were retrieved."""

    if state["retrieved_documents"]:
        return {"retrieved_chunks": len(state["retrieved_documents"])}

    return {"retrieved_chunks": 0}


def generate_response(state: MediDocState):
    """Generate an answer using the retrieved document context."""

    result = generate_answer(
        question=state["question"],
        retrieved_documents=state["retrieved_documents"]
    )

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "retrieved_chunks": result["retrieved_chunks"]
    }


def handle_no_context(state: MediDocState):
    """Return a safe response when no relevant context is found."""

    return {
        "answer": (
            "I couldn't find sufficient information "
            "about this question in the uploaded documents."
        ),
        "sources": [],
        "retrieved_chunks": 0
    }

def route_after_validation(state: MediDocState):
    if state["retrieved_chunks"] > 0:
        return "generate_response"

    return "handle_no_context"


# Create the graph
workflow = StateGraph(MediDocState)

# Register nodes
workflow.add_node("retrieve_documents", retrieve_documents)
workflow.add_node("validate_context", validate_context)
workflow.add_node("generate_response", generate_response)
workflow.add_node("handle_no_context", handle_no_context)

# Connect the nodes
workflow.add_edge(START, "retrieve_documents")
workflow.add_edge("retrieve_documents", "validate_context")

# Conditional routing
workflow.add_conditional_edges(
    "validate_context",
    route_after_validation,
    {
        "generate_response": "generate_response",
        "handle_no_context": "handle_no_context"
    }
)

# Connect both branches to END
workflow.add_edge("generate_response", END)
workflow.add_edge("handle_no_context", END)

# Compile the graph
medidoc_graph = workflow.compile()
