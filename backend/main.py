"""
NEURON — RAG Chatbot Backend (Free Local Version)
Uses HuggingFace models — NO API KEY REQUIRED
Run with: uvicorn main:app --reload --port 8000
"""

import os
import shutil
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="NEURON RAG API - Local", version="6.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
INDEX_DIR  = "faiss_index"
os.makedirs(UPLOAD_DIR, exist_ok=True)

sessions: dict      = {}
uploaded_docs: list = []

# ── PDF + Vector store ────────────────────────────────────────────────────────
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ── Local LLM via HuggingFace pipeline ───────────────────────────────────────
from transformers import pipeline

# Using a small but capable free model (runs on CPU, no GPU required)
# First run will download ~250MB model — subsequent runs are instant
print("Loading local LLM... (first run downloads model ~250MB)")
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",   # Free, runs on CPU, no API key
    max_new_tokens=512,
)
print("✓ Local LLM loaded!")

# ── Free local embeddings ─────────────────────────────────────────────────────
# Uses sentence-transformers (free, runs locally, ~90MB download)
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)


# ── Local LLM answer function ─────────────────────────────────────────────────
def ask_local_llm(question: str, context: str, history: list) -> str:
    history_text = ""
    for h in history[-4:]:
        history_text += f"Q: {h['q']}\nA: {h['a']}\n"

    prompt = f"""Answer the question based on the context below.

Context:
{context[:1500]}

{f'Previous conversation:{chr(10)}{history_text}' if history_text else ''}

Question: {question}

Answer:"""

    try:
        result = generator(prompt, max_new_tokens=300, do_sample=False)
        return result[0]["generated_text"].strip()
    except Exception as e:
        return f"Error generating answer: {str(e)}"


# ── Pydantic models ───────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question:   str
    session_id: str = "default"

class SourceDoc(BaseModel):
    page:    str
    source:  str
    snippet: str

class ChatResponse(BaseModel):
    answer:     str
    sources:    List[SourceDoc]
    session_id: str


# ── API Routes ────────────────────────────────────────────────────────────────

@app.get("/")
def health():
    return {
        "status": "NEURON API is online (Local Free Mode)",
        "model":  "google/flan-t5-base (HuggingFace)",
        "embeddings": "all-MiniLM-L6-v2",
        "docs_indexed": len(uploaded_docs)
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        loader = PyPDFLoader(save_path)
        docs   = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=60)
        chunks   = splitter.split_documents(docs)

        if os.path.exists(INDEX_DIR):
            vs = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
            vs.add_documents(chunks)
        else:
            vs = FAISS.from_documents(chunks, embeddings)

        vs.save_local(INDEX_DIR)
        sessions.clear()

        uploaded_docs.append({
            "name":   file.filename,
            "pages":  len(docs),
            "chunks": len(chunks)
        })

        return {
            "message":     f"✓ {file.filename} ingested successfully",
            "pages":       len(docs),
            "chunks":      len(chunks),
            "total_files": len(uploaded_docs),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not os.path.exists(INDEX_DIR):
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Please upload a PDF first."
        )
    try:
        vs            = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
        relevant_docs = vs.similarity_search(req.question, k=4)
        context       = "\n\n".join([d.page_content for d in relevant_docs])

        if req.session_id not in sessions:
            sessions[req.session_id] = []
        history = sessions[req.session_id]

        answer = ask_local_llm(req.question, context, history)
        history.append({"q": req.question, "a": answer})

        sources = [
            SourceDoc(
                page    = str(doc.metadata.get("page", "?")),
                source  = os.path.basename(doc.metadata.get("source", "unknown")),
                snippet = doc.page_content[:250],
            )
            for doc in relevant_docs
        ]

        return ChatResponse(
            answer     = answer,
            sources    = sources,
            session_id = req.session_id,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/files")
def list_files():
    return {"files": uploaded_docs}


@app.delete("/reset")
def reset():
    if os.path.exists(INDEX_DIR):
        shutil.rmtree(INDEX_DIR)
    if os.path.exists(UPLOAD_DIR):
        shutil.rmtree(UPLOAD_DIR)
        os.makedirs(UPLOAD_DIR)
    sessions.clear()
    uploaded_docs.clear()
    return {"message": "Reset complete. All data cleared."}