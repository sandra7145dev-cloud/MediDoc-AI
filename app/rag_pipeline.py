
from app.vector_store import (
    search_documents_with_scores,
    COLLECTION_NAME
)



# Minimum relevance score (provisional)
RELEVANCE_THRESHOLD = 0.20


def retrieve_context(
    question: str,
    session_id: str,
    k: int = 4,
    collection_name: str = COLLECTION_NAME
):
    """
    Retrieve relevant document chunks and filter
    them using a relevance threshold.
    """

    # Retrieve documents with relevance scores
    scored_documents = search_documents_with_scores(
        query=question,
        session_id=session_id,
        k=k,
        collection_name=collection_name
    )

    relevant_documents = []

    # Accept only documents above the threshold
    for document, score in scored_documents:

        if score >= RELEVANCE_THRESHOLD:

            document.metadata["relevance_score"] = round(
                float(score), 4
            )

            relevant_documents.append(document)

    return relevant_documents


from langchain_core.messages import SystemMessage, HumanMessage

from app.llm import llm



from langchain_core.messages import SystemMessage, HumanMessage

from app.llm import llm


def generate_answer(
    question: str,
    retrieved_documents
):
    """
    Generate an answer and return its source information.
    """

    # Check whether relevant documents were retrieved
    if not retrieved_documents:
        return {
            "answer": (
                "I couldn't find sufficient information "
                "about this question in the uploaded documents."
            ),
            "sources": [],
            "retrieved_chunks": 0
        }

    # Combine retrieved chunks into one context
    context = "\n\n".join(
        document.page_content
        for document in retrieved_documents
    )

    # Define instructions for the language model
    system_prompt = """
    You are MediDoc AI, a clinical knowledge
    and document intelligence assistant.

    Answer the user's question using ONLY the
    information provided in the document context.

    Do not invent medical facts or information.

    If the context does not contain sufficient
    information, clearly say that the uploaded
    documents do not provide enough information.

    This application provides educational reference
    information, not medical diagnosis or treatment advice.
    """

    # Send the question and context to Groq
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=f"""
                Document Context:
                {context}

                User Question:
                {question}
                """
            )
        ]
    )

    # Extract source information from document metadata
    sources = []

    for document in retrieved_documents:

        source_info = {
            "filename": document.metadata.get("source"),
            "page": document.metadata.get("page")
        }

        if source_info not in sources:
            sources.append(source_info)

    # Return answer and sources
    return {
        "answer": response.content,
        "sources": sources,
        "retrieved_chunks": len(retrieved_documents)
    }
