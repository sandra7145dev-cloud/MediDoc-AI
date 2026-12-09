
from typing import TypedDict
from langchain_core.documents import Document
from app.rag_pipeline import retrieve_context, generate_answer
from app.memory import get_chat_history
from langgraph.graph import StateGraph, START, END
from app.llm import llm



class MediDocState(TypedDict):
    question: str
    session_id: str
    collection_name: str

    # Conversation memory
    chat_history: list[dict]
    rewritten_question: str

    # RAG results
    retrieved_documents: list[Document]
    answer: str
    sources: list[dict]
    retrieved_chunks: int



def load_conversation_history(state: MediDocState):
    """Load previous messages for the current session."""

    history = get_chat_history(
        session_id=state["session_id"],
        limit=10
    )

    return {
        "chat_history": history
    }



def rewrite_question(state: MediDocState):
    """Convert follow-up questions into standalone questions."""

    question = state["question"]
    history = state.get("chat_history", [])

    # No previous conversation: use the original question.
    if not history:
        return {
            "rewritten_question": question
        }

    conversation = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in history
    )

    prompt = f"""
    You are a question-rewriting assistant.

    Use the conversation history to understand
    the user's current question.

    Rewrite the current question as a standalone
    question that can be understood without
    previous conversation context.

    Rules:
    - Preserve the user's original meaning.
    - Resolve references such as it, its, they, and them.
    - Do not answer the question.
    - Do not add facts that are not in the conversation.
    - If the question is already clear, keep it unchanged.
    - Return only the rewritten question.

    Conversation History:
    {conversation}

    Current Question:
    {question}

    Standalone Question:
    """

    response = llm.invoke(prompt)

    rewritten_question = response.content.strip()

    if not rewritten_question:
        rewritten_question = question

    return {
        "rewritten_question": rewritten_question
    }


# TypedDict	Defines the structure of our state using named fields.
# Document	Represents a document or a retrieved text chunk.
# question	Stores the user's current question.
# session_id	Identifies which user's documents to search.
# collection_name	Specifies which ChromaDB collection to use.
# retrieved_documents	Holds the matching document chunks.
# answer	Holds Groq's generated answer.
# sources	Holds source filenames and page numbers.
# retrieved_chunks	Counts the retrieved relevant chunks.





def retrieve_documents(state: MediDocState):
    """Retrieve relevant document chunks using the rewritten question."""

    documents = retrieve_context(
        question=state["rewritten_question"],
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
        question=state["rewritten_question"],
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
workflow.add_node(
    "load_conversation_history",
    load_conversation_history
)

workflow.add_node(
    "rewrite_question",
    rewrite_question
)
workflow.add_node("retrieve_documents", retrieve_documents)
workflow.add_node("validate_context", validate_context)
workflow.add_node("generate_response", generate_response)
workflow.add_node("handle_no_context", handle_no_context)

# Connect the nodes
workflow.add_edge(START, "load_conversation_history")
workflow.add_edge(
    "load_conversation_history",
    "rewrite_question"
)
workflow.add_edge(
    "rewrite_question",
    "retrieve_documents"
)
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
