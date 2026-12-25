"""
Session 5 (LangChain GenAI Projects) | Shared RAG Core Utilities
Handles:
  - Deterministic ~300-char / 50-char overlap chunking of coaching_prospectus.txt
  - Gemini free-tier embeddings (same model for storing and searching)
  - Persistent ChromaDB collection 'prospectus_chunks' inside folder 'chroma_store'
  - LangChain RAG chain (temperature=0) with strict 'Please call the office' fallback rule
"""

import os
import chromadb
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROSPECTUS_PATH = os.path.join(BASE_DIR, "coaching_prospectus.txt")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_store")
COLLECTION_NAME = "prospectus_chunks"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.environ.get("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")


def get_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return api_key


def split_text_chars(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split text into overlapping character chunks (~300 chars, 50-char overlap),
    snapping near word/newline boundaries so words are not split mid-word.
    """
    cleaned = text.strip()
    n = len(cleaned)
    chunks = []
    start = 0
    idx = 1

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window_start = max(start + chunk_size // 2, end - 60)
            para_pos = cleaned.rfind("\n\n", window_start, end)
            nl_pos = cleaned.rfind("\n", window_start, end)
            sp_pos = cleaned.rfind(" ", window_start, end)
            if para_pos != -1:
                end = para_pos
            elif nl_pos != -1:
                end = nl_pos
            elif sp_pos != -1:
                end = sp_pos

        chunk_str = cleaned[start:end].strip()
        if chunk_str:
            chunks.append({
                "chunk_id": f"chunk_{idx:03d}",
                "char_len": len(chunk_str),
                "text": chunk_str,
            })
            idx += 1

        if end >= n:
            break
        next_start = max(start + 1, end - chunk_overlap)
        if next_start > 0 and next_start < n and not cleaned[next_start - 1].isspace():
            sp = cleaned.find(" ", next_start, end)
            if sp != -1:
                next_start = sp + 1
        start = next_start

    return chunks


def load_prospectus_chunks(prospectus_path: str = PROSPECTUS_PATH) -> list[dict]:
    with open(prospectus_path, "r", encoding="utf-8") as f:
        text = f.read()
    return split_text_chars(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def get_embeddings_model() -> GoogleGenerativeAIEmbeddings:
    """Create the Gemini embeddings client (used identically for storing and searching)."""
    api_key = get_api_key()
    return GoogleGenerativeAIEmbeddings(
        model=EMBED_MODEL,
        google_api_key=api_key,
    )


def get_llm() -> ChatGoogleGenerativeAI:
    """Create the Gemini chat model at temperature=0."""
    api_key = get_api_key()
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=api_key,
        temperature=0,
    )


def build_or_load_chroma(
    force_rebuild: bool = False,
    prospectus_path: str = PROSPECTUS_PATH,
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
):
    """
    Create or load persistent ChromaDB collection 'prospectus_chunks' inside 'chroma_store'.
    Returns (collection, embeddings_model, chunks_list).
    """
    chunks = load_prospectus_chunks(prospectus_path)
    embeddings_model = get_embeddings_model()
    client = chromadb.PersistentClient(path=chroma_dir)

    if force_rebuild:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if force_rebuild or collection.count() == 0:
        texts = [c["text"] for c in chunks]
        vectors = embeddings_model.embed_documents(texts)
        collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            documents=texts,
            embeddings=vectors,
            metadatas=[{"char_len": c["char_len"], "source": os.path.basename(prospectus_path)} for c in chunks],
        )

    return collection, embeddings_model, chunks


def retrieve_top_k(question: str, collection, embeddings_model, k: int = 3) -> list[dict]:
    """Embed `question` with the same embedding model and return top-k chunks with distances."""
    q_vec = embeddings_model.embed_query(question)
    n_res = min(k, max(1, collection.count()))
    res = collection.query(query_embeddings=[q_vec], n_results=n_res)

    ids = res["ids"][0] if res.get("ids") else []
    docs = res["documents"][0] if res.get("documents") else []
    dists = res["distances"][0] if res.get("distances") else []

    hits = []
    for cid, doc, dist in zip(ids, docs, dists):
        hits.append({
            "chunk_id": str(cid),
            "text": doc,
            "distance": round(float(dist), 4),
        })
    return hits


def build_rag_prompt_chain(llm=None):
    """Build the LangChain LCEL prompt | llm | StrOutputParser chain with strict fallback rule."""
    active_llm = llm if llm is not None else get_llm()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are the official helpdesk assistant for Pragati Tech & Coaching Academy.\n"
            "Answer the user's question using ONLY the retrieved context chunks below.\n"
            "Do not use outside knowledge or invent any fee, timing, or policy.\n"
            "If the context lacks the answer, say: Please call the office\n\n"
            "Retrieved Context:\n{context}\n\n"
            "Important rule: If the context lacks the answer, say: Please call the office",
        ),
        ("human", "{question}"),
    ])
    return prompt | active_llm | StrOutputParser()


def ask_rag(
    question: str,
    collection,
    embeddings_model,
    rag_chain=None,
    k: int = 3,
) -> dict:
    """
    End-to-end RAG query:
      1. Retrieve top-k chunks from ChromaDB 'prospectus_chunks'
      2. Pass ONLY those chunks as context to the LLM (temperature=0)
      3. Return answer, retrieved chunks, chunk_ids, and formatted context string
    """
    retrieved = retrieve_top_k(question, collection, embeddings_model, k=k)
    context_str = "\n\n".join(
        f"[{h['chunk_id']} | distance={h['distance']}]\n{h['text']}" for h in retrieved
    )
    chain = rag_chain if rag_chain is not None else build_rag_prompt_chain()
    answer = chain.invoke({"context": context_str, "question": question}).strip()

    return {
        "question": question,
        "answer": answer,
        "retrieved_chunk_ids": [h["chunk_id"] for h in retrieved],
        "retrieved_chunks": retrieved,
        "context_text": context_str,
    }
