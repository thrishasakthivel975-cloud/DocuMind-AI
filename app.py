import os
import hashlib
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai

load_dotenv()

st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")
st.title("📚 DocuMind AI")
st.caption("Ask questions from your own documents. Answers are grounded in retrieved passages.")

API_KEY = os.getenv("GEMINI_API_KEY")
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.8-flash"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 4
MIN_SIMILARITY = 0.35

if not API_KEY:
    st.error("GEMINI_API_KEY is missing. Add it to your .env file and restart the app.")
    st.stop()

client = genai.Client(api_key=API_KEY)

def read_uploaded_file(uploaded_file):
    name = uploaded_file.name
    data = uploaded_file.getvalue()
    if name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((page_number, text))
        return [(name, page_no, text) for page_no, text in pages]
    if name.lower().endswith(".txt"):
        return [(name, 1, data.decode("utf-8", errors="ignore"))]
    raise ValueError("Only PDF and TXT files are supported.")

def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks

def embed_texts(texts):
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
    )
    return [np.array(item.values, dtype=np.float32) for item in response.embeddings]

def cosine_similarity(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)

def build_index(uploaded_files):
    records = []
    for uploaded in uploaded_files:
        for filename, page_number, page_text in read_uploaded_file(uploaded):
            for chunk_number, chunk in enumerate(split_into_chunks(page_text), start=1):
                records.append({
                    "source": filename,
                    "page": page_number,
                    "chunk": chunk_number,
                    "text": chunk,
                })
    if not records:
        raise ValueError("No readable text was found. If your PDF is scanned, convert it to a text-based PDF first.")
    vectors = embed_texts([record["text"] for record in records])
    for record, vector in zip(records, vectors):
        record["embedding"] = vector
    return records

def retrieve(question, records):
    query_vector = embed_texts([question])[0]
    ranked = []
    for record in records:
        score = cosine_similarity(query_vector, record["embedding"])
        ranked.append((score, record))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[:TOP_K]

def generate_answer(question, retrieved):
    context_parts = []
    for score, item in retrieved:
        context_parts.append(
            f"[Source: {item['source']} | Page: {item['page']} | Chunk: {item['chunk']} | Similarity: {score:.3f}]\n"
            f"{item['text']}"
        )
    context = "\n\n".join(context_parts)
    prompt = f"""
You are a document question-answering assistant.
Answer the question using ONLY the document excerpts below.
Do not use outside knowledge or guess.
If the excerpts do not contain enough information to answer, reply exactly:
"Not found in the uploaded documents."
When you answer, include source citations in this format: [filename, page X].
Keep the answer clear and concise.

DOCUMENT EXCERPTS:
{context}

QUESTION:
{question}
"""
    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
    )
    return response.text or "Not found in the uploaded documents."

if "records" not in st.session_state:
    st.session_state.records = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

with st.sidebar:
    st.header("1. Upload documents")
    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Process documents", type="primary", disabled=not uploaded_files):
        with st.spinner("Reading, chunking and embedding your documents..."):
            try:
                st.session_state.records = build_index(uploaded_files)
                st.session_state.indexed_files = [f.name for f in uploaded_files]
                st.success(f"Processed {len(st.session_state.records)} text chunks.")
            except Exception as exc:
                st.error(f"Could not process documents: {exc}")
    if st.session_state.records:
        st.success("Documents are ready.")
        st.write("**Indexed files**")
        for filename in st.session_state.indexed_files:
            st.write(f"• {filename}")
        if st.button("Clear indexed documents"):
            st.session_state.records = []
            st.session_state.indexed_files = []
            st.rerun()

st.header("2. Ask a question")
question = st.text_input("Enter a question based on your uploaded documents")
if st.button("Get answer", disabled=(not question.strip() or not st.session_state.records)):
    with st.spinner("Finding relevant passages and generating an answer..."):
        try:
            results = retrieve(question, st.session_state.records)
            best_score = results[0][0] if results else 0.0
            if not results or best_score < MIN_SIMILARITY:
                answer = "Not found in the uploaded documents."
            else:
                answer = generate_answer(question, results)
            st.subheader("Answer")
            st.write(answer)
            st.subheader("Retrieved passages")
            st.caption("These are the document chunks selected by semantic similarity.")
            for score, item in results:
                with st.expander(
                    f"{item['source']} · Page {item['page']} · Chunk {item['chunk']} · Similarity {score:.3f}"
                ):
                    st.write(item["text"])
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")

st.divider()
st.caption("Privacy note: uploaded document text is sent to the configured Gemini API for embeddings and answer generation. Do not upload confidential documents.")
