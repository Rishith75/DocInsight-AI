# PDF RAG Question Answering Chatbot

## Project Overview

This is a portfolio-ready PDF Question Answering chatbot built with Retrieval-Augmented Generation (RAG). RAG helps an AI answer questions from your own documents: instead of relying only on what the model already knows, the app first finds relevant passages in uploaded PDFs and gives those passages to the model as context. This makes answers more grounded, explainable, and useful for document-based questions.

Users can upload one or more PDFs, create a local FAISS knowledge base, and ask questions in a chat interface. Every answer includes the retrieved PDF chunks, document names, page numbers, and similarity scores used to generate it.

## Features

- Upload and search across multiple PDF files simultaneously.
- Extract text and page-level metadata with `pypdf`.
- Split PDFs into overlapping chunks for effective retrieval.
- Generate free local embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Store and search vectors with FAISS.
- Generate grounded answers with Groq (`llama-3.3-70b-versatile`, with a fallback model).
- Display retrieved document name, page number, similarity score, and source chunk below every answer.
- Maintain chat history during the active session and clear it with one click.
- Show knowledge-base statistics: documents, pages, chunks, embedding model, LLM, and vector store.
- Avoid rebuilding the FAISS index when the uploaded PDFs have not changed.
- Handle invalid, empty, encrypted, or missing PDFs and missing API keys with clear messages.

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | Python |
| RAG Framework | LangChain |
| LLM | Groq (`llama-3.3-70b-versatile`) |
| Embeddings | HuggingFaceEmbeddings (`sentence-transformers/all-MiniLM-L6-v2`) |
| Vector Database | FAISS |
| PDF Reader | pypdf |

## System Architecture

```mermaid
graph TD
A[Upload PDF] --> B[Extract Text]
B --> C[Split into Chunks]
C --> D[Generate Embeddings]
D --> E[Store in FAISS]
E --> F[User Question]
F --> G[Similarity Search]
G --> H[Retrieve Relevant Chunks]
H --> I[Groq LLM]
I --> J[Answer + Sources]
```

## Installation

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The free Hugging Face embedding model is downloaded once, then loaded from the local cache for later runs.

## Get a Free Groq API Key

1. Create a free account at [GroqCloud](https://console.groq.com/).
2. Open **API Keys** in the Groq console.
3. Create and copy an API key.
4. Paste the key into the Streamlit sidebar when running the app.

Never add your API key to source code or commit it to Git. Revoke any key that is accidentally exposed.

## Run Locally

```powershell
streamlit run app.py
```

Open the displayed local URL (usually `http://localhost:8501`), upload PDFs, select **Create Knowledge Base**, then ask a question.

## Folder Structure

```text
PDF Q&A Chatbot/
|-- app.py                  # Streamlit UI and RAG pipeline
|-- requirements.txt        # Python dependencies
|-- .streamlit/config.toml  # Local Streamlit configuration
|-- README.md               # Project documentation
`-- .gitignore              # Git ignore rules
```

## Future Improvements

- Persist FAISS indexes between app sessions.
- Add OCR support for scanned PDFs.
- Add document deletion and knowledge-base management.
- Support citations that open a PDF at the exact source page.
- Add conversation-aware follow-up questions.
