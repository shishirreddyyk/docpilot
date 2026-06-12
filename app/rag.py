"""The RAG chain.

retrieve(top-k similar chunks) -> stuff into a grounded prompt -> LLM -> answer.
The prompt forces the model to answer ONLY from retrieved context and to say
"I don't know" otherwise, which is the main lever against hallucination.
"""
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.config import settings
from app.models import get_embeddings, get_chat_model


SYSTEM_PROMPT = (
    "You are a precise assistant that answers questions using ONLY the provided "
    "context. If the answer is not in the context, say you don't know - never "
    "invent facts. When you answer, mention the source file(s) you relied on."
)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def _get_retriever():
    vectorstore = Chroma(
        collection_name=settings.collection,
        persist_directory=settings.chroma_dir,
        embedding_function=get_embeddings(),
    )
    return vectorstore.as_retriever(search_kwargs={"k": settings.top_k})


def _format_docs(docs):
    blocks = []
    for d in docs:
        source = d.metadata.get("source", "unknown")
        blocks.append(f"[source: {source}]\n{d.page_content}")
    return "\n\n".join(blocks)


def answer(question: str):
    retriever = _get_retriever()
    docs = retriever.invoke(question)
    context = _format_docs(docs)

    chain = PROMPT | get_chat_model() | StrOutputParser()
    response = chain.invoke({"context": context, "question": question})

    sources = sorted({d.metadata.get("source", "unknown") for d in docs})
    return {"answer": response, "sources": sources}


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What is this document about?"
    result = answer(q)
    print(result["answer"])
    print("\nSources:", ", ".join(result["sources"]))
