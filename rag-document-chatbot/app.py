"""
app.py — Streamlit UI for the RAG Document Chatbot.

Run with:
    streamlit run app.py

Upload one or more PDF / TXT files, click "Build knowledge base", then chat.
Every answer is grounded in your documents and shows the sources it used.
"""
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from rag_engine import RAGEngine

load_dotenv()

st.set_page_config(page_title="RAG Document Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 RAG Document Chatbot")
st.caption(
    "Upload your documents and ask questions — answers are grounded in your files, "
    "not the model's imagination."
)

if "engine" not in st.session_state:
    st.session_state.engine = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: document upload & indexing -----------------------------------
with st.sidebar:
    st.header("📄 Your documents")

    if not os.getenv("OPENAI_API_KEY"):
        st.warning("Set OPENAI_API_KEY in a .env file to enable answers.")

    uploaded = st.file_uploader(
        "Upload PDF / TXT / MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Build knowledge base", type="primary", disabled=not uploaded):
        with st.spinner("Reading and indexing your documents..."):
            tmp_paths = []
            for f in uploaded:
                suffix = os.path.splitext(f.name)[1]
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp.write(f.read())
                tmp.flush()
                tmp_paths.append(tmp.name)

            engine = RAGEngine()
            n_chunks = engine.ingest_paths(tmp_paths)
            st.session_state.engine = engine
            st.session_state.messages = []

        st.success(f"Indexed {len(uploaded)} file(s) into {n_chunks} chunks. Ask away!")

# --- Main: chat ------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your documents...")
if question:
    if st.session_state.engine is None:
        st.warning("Please upload documents and build the knowledge base first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.engine.ask(question)
                answer = result["answer"]
                st.markdown(answer)

                with st.expander("📎 Sources used"):
                    for i, doc in enumerate(result["sources"], 1):
                        src = doc.metadata.get("source", "document")
                        st.markdown(f"**{i}.** `{os.path.basename(src)}`")
                        st.caption(doc.page_content[:300] + "...")

        st.session_state.messages.append({"role": "assistant", "content": answer})
