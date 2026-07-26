"""Portfolio-ready RAG PDF question-answering chatbot.

The app keeps PDF data in the Streamlit session and uses a local Hugging Face
embedding model, FAISS vector search, and Groq for answer generation.
"""

import hashlib
import io
import os
from collections.abc import Callable, Iterable

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


PRIMARY_MODEL = "llama-3.3-70b-versatile"
FALLBACK_MODEL = "llama-3.1-8b-instant"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1_000
CHUNK_OVERLAP = 150

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")


def initialize_session_state() -> None:
    """Create all state values once so chat and knowledge base survive reruns."""
    defaults = {
        "chat_history": [],
        "vector_store": None,
        "knowledge_base_fingerprint": None,
        "knowledge_base_stats": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the free embedding model from the local Hugging Face cache."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"local_files_only": True},
    )


def get_upload_fingerprint(uploaded_files: Iterable) -> str:
    """Create a stable signature to avoid rebuilding an unchanged knowledge base."""
    digest = hashlib.sha256()
    for uploaded_file in sorted(uploaded_files, key=lambda item: item.name):
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(uploaded_file.getvalue())
    return digest.hexdigest()


def parse_pdfs(
    uploaded_files: Iterable, progress_callback: Callable[[float, str], None] | None = None
) -> tuple[list[Document], list[str], int]:
    """PDF parsing: extract selectable text and attach document/page metadata."""
    documents: list[Document] = []
    skipped_files: list[str] = []
    readable_pdf_count = 0
    files = list(uploaded_files)

    for file_index, uploaded_file in enumerate(files, start=1):
        if progress_callback:
            progress_callback((file_index - 1) / max(len(files), 1) * 0.45, f"Reading {uploaded_file.name}...")
        try:
            reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
            if reader.is_encrypted:
                skipped_files.append(f"{uploaded_file.name} (password protected)")
                continue

            file_has_text = False
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    file_has_text = True
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={"source": uploaded_file.name, "page": page_number},
                        )
                    )
            if file_has_text:
                readable_pdf_count += 1
            else:
                skipped_files.append(f"{uploaded_file.name} (empty or no extractable text)")
        except Exception:
            skipped_files.append(f"{uploaded_file.name} (invalid or unreadable PDF)")

    if progress_callback:
        progress_callback(0.45, "PDF text extraction complete.")
    return documents, skipped_files, readable_pdf_count


def build_knowledge_base(
    uploaded_files: Iterable, progress_callback: Callable[[float, str], None] | None = None
) -> tuple[FAISS, dict, list[str]]:
    """Chunk text, create embeddings, and store vectors in FAISS."""
    pages, skipped_files, readable_pdf_count = parse_pdfs(uploaded_files, progress_callback)
    if not pages:
        raise ValueError("No readable text was found. Upload a valid, text-based PDF file.")

    # Chunking: overlap preserves context that spans adjacent chunks.
    if progress_callback:
        progress_callback(0.55, "Splitting pages into text chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("The uploaded PDFs did not produce any text chunks.")

    # Embeddings: transform chunks into semantic vectors using the local model.
    if progress_callback:
        progress_callback(0.65, "Generating local Hugging Face embeddings...")
    vector_store = FAISS.from_documents(chunks, get_embeddings())
    if progress_callback:
        progress_callback(1.0, "FAISS knowledge base created.")

    stats = {
        "documents": readable_pdf_count,
        "pages": len(pages),
        "chunks": len(chunks),
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": PRIMARY_MODEL,
        "vector_store": "FAISS",
    }
    return vector_store, stats, skipped_files


def get_llm(groq_api_key: str, model_name: str = PRIMARY_MODEL) -> ChatGroq:
    """Create a Groq client only when the user submits a question."""
    return ChatGroq(groq_api_key=groq_api_key, model_name=model_name, temperature=0)


def retrieve_sources(question: str, vector_store: FAISS) -> list[dict]:
    """Vector search: find the four most relevant FAISS chunks for the question."""
    matches = vector_store.similarity_search_with_score(question, k=4)
    sources = []
    for document, distance in matches:
        # FAISS returns L2 distance. Convert it to an easy-to-read 0-1 relevance score.
        similarity = 1 / (1 + float(distance))
        sources.append({"document": document, "similarity": round(similarity, 3)})
    return sources


def construct_prompt(question: str, sources: list[dict]) -> list:
    """Prompt construction: give Groq only retrieved PDF context and the question."""
    context = "\n\n".join(
        "Document: {source} | Page: {page}\n{content}".format(
            source=item["document"].metadata["source"],
            page=item["document"].metadata["page"],
            content=item["document"].page_content,
        )
        for item in sources
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer only from the supplied PDF context. If the answer is not present, say so clearly. "
                "Use concise language and cite the document name and page number.\n\nPDF context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    return prompt.format_messages(context=context, question=question)


def generate_answer(question: str, vector_store: FAISS, groq_api_key: str) -> tuple[str, list[dict], str]:
    """Retrieval + LLM response: search FAISS, build context, and ask Groq."""
    sources = retrieve_sources(question, vector_store)
    messages = construct_prompt(question, sources)
    try:
        response = get_llm(groq_api_key).invoke(messages)
        return response.content, sources, PRIMARY_MODEL
    except Exception as primary_error:
        try:
            response = get_llm(groq_api_key, FALLBACK_MODEL).invoke(messages)
            return response.content, sources, FALLBACK_MODEL
        except Exception as fallback_error:
            raise RuntimeError(
                "Groq could not generate an answer. Check your API key, internet connection, and Groq usage limits. "
                f"Details: {fallback_error}"
            ) from primary_error


def render_sources(sources: list[dict]) -> None:
    """Explainability: display every retrieved chunk used to ground an answer."""
    with st.expander("Retrieved Context", expanded=False):
        for index, item in enumerate(sources, start=1):
            document = item["document"]
            st.markdown(f"**Source {index}: {document.metadata['source']} — page {document.metadata['page']}**")
            st.caption(f"Similarity score: {item['similarity']:.3f}")
            st.write(document.page_content)
            if index < len(sources):
                st.divider()


def render_chat_history() -> None:
    """Render previous questions, answers, and their explainable retrieval context."""
    for message in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(message["question"])
        with st.chat_message("assistant"):
            st.write(message["answer"])
            st.caption(f"Generated with Groq: {message['model']}")
            render_sources(message["sources"])


def render_knowledge_base_statistics() -> None:
    """Show the current knowledge base details in a portfolio-friendly format."""
    stats = st.session_state.knowledge_base_stats
    if not stats:
        return
    st.subheader("Knowledge Base")
    first, second, third = st.columns(3)
    first.metric("Documents", stats["documents"])
    second.metric("Pages", stats["pages"])
    third.metric("Chunks", stats["chunks"])
    st.caption(
        f"Embedding Model: `{stats['embedding_model']}`  |  "
        f"LLM: `{stats['llm_model']}`  |  Vector Store: `{stats['vector_store']}`"
    )


initialize_session_state()

with st.sidebar:
    st.title("PDF RAG Chatbot")
    st.write("A portfolio project that answers questions from uploaded PDFs using Retrieval-Augmented Generation.")
    st.caption("Your PDFs are chunked, embedded locally, searched with FAISS, and sent as context to Groq.")
    st.divider()

    st.subheader("Knowledge Base Setup")
    groq_api_key = st.text_input(
        "Groq API key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Used only when generating an answer with Groq.",
    )
    uploaded_files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)
    st.caption(f"PDFs selected: {len(uploaded_files) if uploaded_files else 0}")

    if st.button("Create Knowledge Base", type="primary", use_container_width=True):
        if not uploaded_files:
            st.error("Upload at least one PDF before creating a knowledge base.")
        else:
            fingerprint = get_upload_fingerprint(uploaded_files)
            if fingerprint == st.session_state.knowledge_base_fingerprint:
                st.info("This knowledge base is already up to date. Upload different PDFs to rebuild it.")
            else:
                progress_bar = st.progress(0, text="Preparing PDFs...")

                def update_progress(value: float, text: str) -> None:
                    progress_bar.progress(int(value * 100), text=text)

                try:
                    store, stats, skipped = build_knowledge_base(uploaded_files, update_progress)
                    st.session_state.vector_store = store
                    st.session_state.knowledge_base_stats = stats
                    st.session_state.knowledge_base_fingerprint = fingerprint
                    st.session_state.chat_history = []
                    st.success(f"Knowledge base ready: {stats['documents']} PDFs, {stats['pages']} pages, {stats['chunks']} chunks.")
                    if skipped:
                        st.warning("Skipped: " + "; ".join(skipped))
                except ValueError as error:
                    st.warning(str(error))
                except Exception as error:
                    st.error(f"Could not create the knowledge base: {error}")
                finally:
                    progress_bar.empty()

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.success("Chat history cleared.")

    st.divider()
    st.caption(f"Embeddings: {EMBEDDING_MODEL}")
    st.caption(f"LLM: {PRIMARY_MODEL}")

st.title("📄 PDF Question Answering Chatbot")
st.write("Ask grounded questions across one or more uploaded PDF documents.")
render_knowledge_base_statistics()
st.divider()
render_chat_history()

question = st.chat_input("Ask a question about your PDFs")
if question is not None:
    if not question.strip():
        st.warning("Enter a question before requesting an answer.")
    elif st.session_state.vector_store is None:
        st.warning("Create a knowledge base from one or more PDFs before asking a question.")
    elif not groq_api_key.strip():
        st.error("Enter your Groq API key in the sidebar before asking a question.")
    else:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching FAISS and generating a grounded answer..."):
                try:
                    answer, sources, model_used = generate_answer(
                        question, st.session_state.vector_store, groq_api_key.strip()
                    )
                    st.write(answer)
                    st.caption(f"Generated with Groq: {model_used}")
                    render_sources(sources)
                    st.session_state.chat_history.append(
                        {"question": question, "answer": answer, "sources": sources, "model": model_used}
                    )
                except RuntimeError as error:
                    st.error(str(error))
                except Exception as error:
                    st.error(f"An unexpected error occurred while answering: {error}")

if st.session_state.vector_store is None:
    st.info("Upload text-based PDF files in the sidebar and select Create Knowledge Base to get started.")
