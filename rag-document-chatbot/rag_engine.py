"""
rag_engine.py
-------------
Core Retrieval-Augmented Generation (RAG) logic.

Pipeline:
    1. Load documents (PDF / TXT / MD)
    2. Split them into overlapping chunks
    3. Embed the chunks into a FAISS vector store
    4. Retrieve the most relevant chunks for a question
    5. Ask the LLM to answer using ONLY those chunks (grounded answers)

The LLM never answers from "memory" — it answers from your documents, which
is what makes the responses trustworthy for business use.
"""
from __future__ import annotations

import os
from typing import List

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the context "
    "provided below. If the answer is not contained in the context, reply: "
    '"I couldn\'t find that in the documents." Keep answers concise and factual.\n\n'
    "Context:\n{context}"
)


class RAGEngine:
    """A small, self-contained RAG engine backed by an in-memory FAISS index."""

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.llm = ChatOpenAI(model=model, temperature=temperature)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=150
        )
        self.vectorstore: FAISS | None = None
        self.chain = None

    def _load_file(self, path: str) -> List[Document]:
        """Load a single file, picking the right loader from its extension."""
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            return PyPDFLoader(path).load()
        return TextLoader(path, encoding="utf-8").load()

    def ingest_paths(self, paths: List[str]) -> int:
        """Load and index a list of files. Returns the number of chunks indexed."""
        docs: List[Document] = []
        for path in paths:
            docs.extend(self._load_file(path))
        return self._index(docs)

    def _index(self, docs: List[Document]) -> int:
        chunks = self.splitter.split_documents(docs)
        if not chunks:
            raise ValueError("No text could be extracted from the provided files.")

        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})

        prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", "{input}")]
        )
        document_chain = create_stuff_documents_chain(self.llm, prompt)
        self.chain = create_retrieval_chain(retriever, document_chain)
        return len(chunks)

    def ask(self, question: str) -> dict:
        """Answer a question against the indexed documents.

        Returns a dict with the answer text and the source chunks that were
        used, so the UI can show where the answer came from.
        """
        if self.chain is None:
            raise RuntimeError("No documents indexed yet — call ingest_paths() first.")

        result = self.chain.invoke({"input": question})
        return {
            "answer": result["answer"],
            "sources": result.get("context", []),
        }
