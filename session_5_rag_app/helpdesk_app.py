"""
Session 5 (LangChain GenAI Projects) | Task 4
Streamlit RAG Helpdesk Chat App for Pragati Tech & Coaching Academy.

Run locally only:
  set GEMINI_API_KEY=your_gemini_api_key
  streamlit run session_5_rag_app/helpdesk_app.py
"""

import streamlit as st

from rag_core import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL,
    LLM_MODEL,
    build_or_load_chroma,
    build_rag_prompt_chain,
    ask_rag,
)

st.set_page_config(
    page_title="Pragati Tech & Coaching Academy — RAG Helpdesk",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def load_rag_resources():
    """Load the persistent ChromaDB collection, Gemini embeddings, and RAG chain once."""
    collection, embeddings_model, _ = build_or_load_chroma(force_rebuild=False)
    rag_chain = build_rag_prompt_chain()
    return collection, embeddings_model, rag_chain


# Initialize chat history in st.session_state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Load cached ChromaDB collection & RAG chain once
try:
    collection, embeddings_model, rag_chain = load_rag_resources()
    init_error = None
except Exception as exc:
    collection, embeddings_model, rag_chain = None, None, None
    init_error = str(exc)

# --- Sidebar ---
with st.sidebar:
    st.header("🎓 Prospectus Knowledge Base")
    if init_error:
        st.error(f"Initialization Error: {init_error}")
    else:
        st.metric("Stored Chunks", collection.count())
        st.write(f"**Collection:** `{COLLECTION_NAME}`")
        st.write(f"**Store Path:** `chroma_store/`")
        st.write(f"**Embeddings:** `{EMBED_MODEL}`")
        st.write(f"**Chat Model:** `{LLM_MODEL}` (`temp=0`)")

    st.divider()
    st.subheader("5 Sample Questions to Try")
    st.caption("1. What is the upfront tuition fee for Python & SQL Foundation?")
    st.caption("2. What are the Evening Batch timings and max batch size?")
    st.caption("3. How much combined discount do siblings get for 3+ months?")
    st.caption("4. What refund percentage applies if I withdraw within 10 days?")
    st.caption("5. Do you provide hostel accommodation for outstation students?")
    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# --- Main Chat Area ---
st.title("🎓 Pragati Tech & Coaching Academy — RAG Helpdesk")
st.caption(
    "Ask questions grounded strictly in `coaching_prospectus.txt` via ChromaDB (`prospectus_chunks`). "
    "Out-of-scope questions reply: *Please call the office*."
)

# Display conversation history stored in st.session_state
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            chunks_used = msg.get("retrieved_chunks", [])
            ids_preview = ", ".join(h["chunk_id"] for h in chunks_used)
            with st.expander(f"📄 Retrieved Chunks ({len(chunks_used)}: {ids_preview})"):
                for rank, h in enumerate(chunks_used, start=1):
                    st.markdown(f"**{rank}. `{h['chunk_id']}`** (cosine distance: `{h['distance']}`)")
                    st.write(h["text"])
                    if rank < len(chunks_used):
                        st.divider()

# Chat input
user_question = st.chat_input(
    "Ask about courses, fees, batch timings, discounts, doubt clinics, or refund rules..."
)

if user_question:
    cleaned_q = user_question.strip()
    if not cleaned_q:
        st.warning("Please enter a non-empty question.")
    elif init_error:
        st.error(f"Cannot answer because RAG resources failed to load: {init_error}")
    else:
        st.session_state.chat_history.append({"role": "user", "content": cleaned_q})
        with st.chat_message("user"):
            st.markdown(cleaned_q)

        with st.chat_message("assistant"):
            with st.spinner("Searching prospectus_chunks in ChromaDB..."):
                try:
                    result = ask_rag(
                        cleaned_q,
                        collection=collection,
                        embeddings_model=embeddings_model,
                        rag_chain=rag_chain,
                        k=3,
                    )
                    answer_text = result["answer"]
                    chunks_used = result["retrieved_chunks"]
                except Exception as exc:
                    answer_text = f"Sorry, an error occurred ({type(exc).__name__}). Please call the office."
                    chunks_used = []

            st.markdown(answer_text)
            ids_preview = ", ".join(h["chunk_id"] for h in chunks_used)
            with st.expander(f"📄 Retrieved Chunks ({len(chunks_used)}: {ids_preview})"):
                for rank, h in enumerate(chunks_used, start=1):
                    st.markdown(f"**{rank}. `{h['chunk_id']}`** (cosine distance: `{h['distance']}`)")
                    st.write(h["text"])
                    if rank < len(chunks_used):
                        st.divider()

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer_text,
            "retrieved_chunks": chunks_used,
        })
