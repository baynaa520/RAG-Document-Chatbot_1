# 🤖 RAG Document Chatbot

A chatbot that answers questions about **your own documents** — contracts, FAQs,
manuals, reports — using Retrieval-Augmented Generation (RAG). Upload your files,
ask a question in plain English, and get an answer grounded in the documents,
with the exact sources it used.

Built with **Python · Streamlit · LangChain · FAISS · OpenAI API**.

---

## 💡 The problem it solves

Teams waste hours searching through PDFs and policy documents to answer the same
questions over and over. A plain ChatGPT prompt can't help — it doesn't know
*your* documents, and it will confidently make things up (hallucinate).

This app fixes both problems:

- It reads **your** documents and answers only from them.
- If the answer isn't in the documents, it says so instead of inventing one.
- It shows the **source passages** behind every answer, so the response is verifiable.

**Result:** a private, trustworthy "ask-my-documents" assistant that a support
team, HR department, or law firm can rely on.

---

## ✨ Features

- 📄 Upload multiple **PDF / TXT / MD** files at once
- 🧠 Semantic search over your content with a **FAISS** vector index
- 💬 Clean **chat interface** with conversation history
- 📎 **Source citations** shown under every answer
- 🚫 Anti-hallucination prompt — answers only from your documents
- ⚙️ Swappable model (defaults to the fast, low-cost `gpt-4o-mini`)

---

## 🛠️ How it works

```
Documents → Split into chunks → Embed → FAISS vector store
                                              │
                       Question → Embed → Retrieve top matches
                                              │
                          LLM answers using ONLY the retrieved text
```

---

## 🚀 Run it locally

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your OpenAI key
copy .env.example .env        # then edit .env and paste your key

# 4. Launch the app
streamlit run app.py
```

Then upload the included `sample_docs/company_faq.txt` and try questions like:

- *"How long is the free trial?"*
- *"What is the refund policy for monthly plans?"*
- *"Is two-factor authentication supported?"*

---

## 📂 Project structure

```
rag-document-chatbot/
├── app.py             # Streamlit UI
├── rag_engine.py      # RAG pipeline (load → split → embed → retrieve → answer)
├── requirements.txt
├── .env.example
└── sample_docs/
    └── company_faq.txt
```

---

## 🔧 Customization I can do for clients

- Connect to a permanent vector database (Chroma, Pinecone, pgvector)
- Add Google Drive / Notion / website sources
- Swap in the **Claude API** or a private/local model
- Deploy to the cloud with authentication for your team

> Built by a freelance AI automation developer. Need something like this for your
> business? Let's talk.
