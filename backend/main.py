"""
NEURON — RAG Chatbot Backend (Free Local Version) — FIXED v9.0
Uses HuggingFace models — NO API KEY REQUIRED
Run with: uvicorn main:app --reload --port 8000
Then open: http://localhost:8000/ui

FIXES in v9.0 (over v8.0):
 - [FIX 1] Verbatim repetition: n-gram overlap filter rejects answers that
           copy > 40% of any single chunk
 - [FIX 2] Vague/generic answers: chain-of-thought style prompt forces the
           model to reason step-by-step before producing a final answer
 - [FIX 3] Wrong document: per-file similarity scoring picks the MOST
           relevant document, not just the most frequent one
 - [FIX 4] Summarization: dedicated extractive + abstractive two-pass
           summarization pipeline for "summarize" queries
 - [FIX 5] Short answers: min_new_tokens enforced + answer validator that
           retries with a simpler prompt if the first answer is too short
"""

import os
import re
import shutil
import traceback
from typing import List
from collections import Counter as ColCounter

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="NEURON RAG API - Local", version="9.0")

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

print("Loading local LLM... (first run downloads model ~250MB)")
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=512,
)
print("✓ Local LLM loaded!")

# ── Free local embeddings ─────────────────────────────────────────────────────
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)


# ════════════════════════════════════════════════════════════════════════════════
# FIX 3 — RELEVANT DOCUMENT SELECTOR
# Instead of picking the most frequently retrieved document (which can be wrong
# if a short irrelevant doc has many short chunks), we score each candidate
# document by the sum of its chunks' similarity ranks and pick the top scorer.
# ════════════════════════════════════════════════════════════════════════════════
def select_best_source(relevant_docs: list) -> str:
    """
    Score every source by its average rank position among retrieved docs.
    The source whose chunks appear earliest (most relevant) wins.
    """
    source_scores: dict = {}   # source → list of rank positions
    for rank, doc in enumerate(relevant_docs):
        src = os.path.basename(doc.metadata.get("source", "unknown"))
        source_scores.setdefault(src, []).append(rank)

    # Lower average rank = retrieved earlier = more relevant
    best_source = min(
        source_scores,
        key=lambda s: sum(source_scores[s]) / len(source_scores[s])
    )
    return best_source


# ── Deduplicate chunks ────────────────────────────────────────────────────────
def deduplicate_chunks(docs: list) -> list:
    seen = set()
    unique = []
    for doc in docs:
        text = doc.page_content.strip()
        if text not in seen:
            seen.add(text)
            unique.append(doc)
    return unique


# ── Smart context builder ─────────────────────────────────────────────────────
def build_focused_context(relevant_docs: list) -> tuple:
    if not relevant_docs:
        return "", "unknown"

    dominant_source = select_best_source(relevant_docs)   # FIX 3

    focused_docs = [
        doc for doc in relevant_docs
        if os.path.basename(doc.metadata.get("source", "")) == dominant_source
    ]
    if not focused_docs:
        focused_docs = relevant_docs

    focused_docs = deduplicate_chunks(focused_docs)
    context = "\n\n".join([d.page_content.strip() for d in focused_docs])
    return context, dominant_source


# ── Detect query intent ───────────────────────────────────────────────────────
def detect_intent(question: str) -> str:
    """Returns: 'summarize' | 'topic' | 'qa'"""
    q = question.lower().strip()
    summarize_kw = [
        "summarize", "summary", "overview", "brief", "tldr", "tl;dr",
        "what does it say", "what is it about", "give me a summary",
        "sum up", "recap", "key points", "main points"
    ]
    topic_kw = [
        "what topic", "what is this about", "what pdf", "what subject",
        "what kind of document", "what type of document", "what is this document"
    ]
    if any(k in q for k in summarize_kw):
        return "summarize"
    if any(k in q for k in topic_kw):
        return "topic"
    return "qa"


# ════════════════════════════════════════════════════════════════════════════════
# FIX 1 — N-GRAM OVERLAP CHECKER
# Prevents verbatim repetition: if the answer shares too many bigrams with any
# single chunk, it is considered a copy and we fall back.
# ════════════════════════════════════════════════════════════════════════════════
def ngram_overlap(a: str, b: str, n: int = 4) -> float:
    """
    Compute Jaccard similarity of n-grams between strings a and b.
    Returns a float between 0.0 (no overlap) and 1.0 (identical).
    """
    def ngrams(text, n):
        tokens = text.lower().split()
        return set(zip(*[tokens[i:] for i in range(n)]))

    ng_a = ngrams(a, n)
    ng_b = ngrams(b, n)
    if not ng_a or not ng_b:
        return 0.0
    return len(ng_a & ng_b) / len(ng_a | ng_b)


def answer_is_verbatim(answer: str, context: str, threshold: float = 0.40) -> bool:
    """Return True if the answer is essentially a copy of any chunk."""
    chunks = context.split("\n\n")
    for chunk in chunks:
        if ngram_overlap(answer, chunk) >= threshold:
            return True
    return False


# ════════════════════════════════════════════════════════════════════════════════
# FIX 2 & 5 — IMPROVED PROMPT ENGINEERING
# Chain-of-thought style prompts force reasoning before the final answer.
# min_new_tokens = 60 enforces a minimum answer length.
# ════════════════════════════════════════════════════════════════════════════════
def build_prompt(question: str, context: str, history: list, intent: str) -> str:
    ctx = context[:3000]   # expanded from 2500

    history_text = ""
    for h in history[-3:]:
        history_text += f"Previous Q: {h['q']}\nPrevious A: {h['a']}\n"

    if intent == "summarize":
        return (
            "You are a document analyst. Read the excerpts below carefully.\n"
            "Step 1: Identify the main topic.\n"
            "Step 2: List 3-4 key points.\n"
            "Step 3: Write a clear 3-5 sentence summary covering the topic, "
            "key points, and purpose.\n\n"
            f"Document excerpts:\n{ctx}\n\n"
            "Now write the summary (Step 3 only, no bullet points):"
        )

    if intent == "topic":
        return (
            "You are a document classifier. Read the excerpts below.\n"
            "Identify: (1) the main subject, (2) the document type "
            "(e.g. research paper, legal certificate, manual, report), "
            "(3) key entities such as names, organizations, or dates.\n\n"
            f"Document excerpts:\n{ctx}\n\n"
            "Answer in 2-3 sentences:"
        )

    # Default QA — chain-of-thought style (FIX 2)
    return (
        "You are a helpful assistant. Use ONLY the document context below to answer.\n"
        "Do NOT copy sentences from the context. Explain in your own words.\n"
        "Think step by step, then give a clear and complete answer.\n\n"
        f"Document context:\n{ctx}\n\n"
        + (f"Conversation history:\n{history_text}\n" if history_text else "")
        + f"Question: {question}\n\n"
        "Step-by-step reasoning (briefly):\n"
        "Final answer:"
    )


def build_simple_prompt(question: str, context: str) -> str:
    """Simpler fallback prompt used on retry (FIX 5)."""
    ctx = context[:2000]
    return (
        f"Context: {ctx}\n\n"
        f"Based only on the context above, answer this question in 2-3 sentences: "
        f"{question}"
    )


# ── Validate and clean model output ──────────────────────────────────────────
def clean_answer(answer: str) -> str:
    answer = answer.strip()
    # Strip leaked prompt fragments
    for prefix in [
        "Final answer:", "Answer:", "A:", "Response:", "Assistant:",
        "Step-by-step reasoning", "Now write the summary"
    ]:
        if answer.lower().startswith(prefix.lower()):
            answer = answer[len(prefix):].strip()
    # Remove leading colons or dashes
    answer = re.sub(r"^[\-:]+\s*", "", answer)
    return answer.strip()


def is_good_answer(answer: str, context: str) -> bool:
    if not answer or len(answer.strip()) < 30:          # FIX 5 — min length
        return False
    if answer_is_verbatim(answer, context):              # FIX 1 — no verbatim
        return False
    # Reject answers that are just the question repeated
    if answer.strip().endswith("?"):
        return False
    return True


# ════════════════════════════════════════════════════════════════════════════════
# FIX 4 — TWO-PASS EXTRACTIVE + ABSTRACTIVE SUMMARIZATION
# Pass 1: Extract the most informative sentences (extractive).
# Pass 2: Feed extracted sentences to the model for a fluent abstractive summary.
# ════════════════════════════════════════════════════════════════════════════════
def extractive_summary(context: str, n_sentences: int = 6) -> str:
    """
    Simple TF-IDF-style extractive summarization: score sentences by the
    frequency of content words, return the top-n by score in original order.
    """
    sentences = re.split(r'(?<=[.!?])\s+', context)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 40]

    if len(sentences) <= n_sentences:
        return " ".join(sentences)

    # Word frequency (stopword-free)
    stopwords = {
        "the","a","an","is","are","was","were","and","or","but","in",
        "on","at","to","for","of","with","by","from","that","this",
        "it","its","as","be","been","has","have","had","not","no",
        "we","our","their","they","he","she","i","you","can","will"
    }
    word_freq: dict = {}
    for sent in sentences:
        for word in sent.lower().split():
            word = re.sub(r'[^a-z]', '', word)
            if word and word not in stopwords:
                word_freq[word] = word_freq.get(word, 0) + 1

    # Score each sentence
    def score(sent):
        words = [re.sub(r'[^a-z]', '', w.lower()) for w in sent.split()]
        words = [w for w in words if w and w not in stopwords]
        return sum(word_freq.get(w, 0) for w in words) / max(len(words), 1)

    scored = sorted(enumerate(sentences), key=lambda x: score(x[1]), reverse=True)
    top_indices = sorted([i for i, _ in scored[:n_sentences]])
    return " ".join(sentences[i] for i in top_indices)


def summarize_with_extraction(context: str, question: str) -> str:
    """Two-pass summarization: extract → then abstract."""
    extracted = extractive_summary(context, n_sentences=6)
    prompt = (
        "You are a document analyst. Read the key sentences below and write "
        "a clear, fluent 3-5 sentence summary in your own words. "
        "Cover the main topic, purpose, and key findings.\n\n"
        f"Key sentences:\n{extracted}\n\n"
        "Summary:"
    )
    try:
        result = generator(
            prompt,
            max_new_tokens=300,
            min_new_tokens=60,
            do_sample=False,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
        summary = clean_answer(result[0]["generated_text"].strip())
        if is_good_answer(summary, extracted):
            return summary
    except Exception:
        pass
    # Fallback: return the extracted sentences
    return extracted[:800]


# ── Generate fallback answer from context ────────────────────────────────────
def fallback_answer(context: str, intent: str) -> str:
    sentences = re.split(r'(?<=[.!?])\s+', context)
    meaningful = [
        s.strip() for s in sentences
        if len(s.strip()) > 40 and not s.strip().startswith("©")
    ]
    if not meaningful:
        return (
            "I could not generate a clear answer from the document. "
            "Please try a more specific question."
        )
    if intent == "summarize":
        return " ".join(meaningful[:5])
    return " ".join(meaningful[:2])


# ── Main LLM answer function ──────────────────────────────────────────────────
def ask_local_llm(question: str, context: str, history: list) -> str:
    intent = detect_intent(question)

    # FIX 4: use two-pass summarization for summarize queries
    if intent == "summarize":
        return summarize_with_extraction(context, question)

    prompt = build_prompt(question, context, history, intent)

    try:
        result = generator(
            prompt,
            max_new_tokens=350,
            min_new_tokens=60,          # FIX 5: enforce minimum length
            do_sample=False,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,     # FIX 1: reduces repetition at token level
        )
        raw = result[0]["generated_text"].strip()
        answer = clean_answer(raw)

        # FIX 5: if answer is bad, retry with simpler prompt
        if not is_good_answer(answer, context):
            simple_prompt = build_simple_prompt(question, context)
            retry = generator(
                simple_prompt,
                max_new_tokens=250,
                min_new_tokens=40,
                do_sample=False,
                num_beams=2,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
            answer = clean_answer(retry[0]["generated_text"].strip())

        # Final safety net
        if not is_good_answer(answer, context):
            answer = fallback_answer(context, intent)

        return answer

    except Exception as e:
        return f"Error generating answer: {str(e)}"


# ── Pydantic models ───────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question:      str
    session_id:    str = "default"
    source_filter: str = ""

class SourceDoc(BaseModel):
    page:    str
    source:  str
    snippet: str

class ChatResponse(BaseModel):
    answer:     str
    sources:    List[SourceDoc]
    session_id: str
    focused_on: str


# ── API Routes ────────────────────────────────────────────────────────────────

@app.get("/")
def health():
    return {
        "status":       "NEURON API is online (Local Free Mode) v9.0",
        "model":        "google/flan-t5-base (HuggingFace)",
        "embeddings":   "all-MiniLM-L6-v2",
        "docs_indexed": len(uploaded_docs)
    }

@app.get("/ui")
def serve_ui():
    return FileResponse("index.html")


# ── Upload PDF ────────────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        print(f"[1/4] Loading PDF: {file.filename}")
        loader = PyPDFLoader(save_path)
        docs   = loader.load()
        print(f"[1/4] ✓ Loaded {len(docs)} pages")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"PDF load error: {str(e)}")

    try:
        print("[2/4] Splitting into chunks...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,       # slightly larger for richer context per chunk
            chunk_overlap=100,    # more overlap reduces boundary information loss
        )
        chunks = splitter.split_documents(docs)
        print(f"[2/4] ✓ Created {len(chunks)} chunks")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Splitter error: {str(e)}")

    try:
        print("[3/4] Embedding and storing in FAISS...")
        if os.path.exists(INDEX_DIR):
            vs = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
            vs.add_documents(chunks)
        else:
            vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(INDEX_DIR)
        print("[3/4] ✓ FAISS index saved")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"FAISS error: {str(e)}")

    try:
        print("[4/4] Saving metadata...")
        sessions.clear()
        uploaded_docs.append({
            "name":   file.filename,
            "pages":  len(docs),
            "chunks": len(chunks)
        })
        print(f"[4/4] ✓ Done! Total files: {len(uploaded_docs)}")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Metadata error: {str(e)}")

    return {
        "message":     f"✓ {file.filename} ingested successfully",
        "pages":       len(docs),
        "chunks":      len(chunks),
        "total_files": len(uploaded_docs),
    }


# ── Chat ──────────────────────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not os.path.exists(INDEX_DIR):
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Please upload a PDF first."
        )
    try:
        vs = FAISS.load_local(
            INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )

        # Fetch more chunks for summarize/topic; standard k for QA
        intent = detect_intent(req.question)
        k = 10 if intent in ("summarize", "topic") else 7

        relevant_docs = vs.similarity_search(req.question, k=k)

        if req.source_filter:
            filtered = [
                d for d in relevant_docs
                if req.source_filter.lower() in
                   os.path.basename(d.metadata.get("source", "")).lower()
            ]
            if filtered:
                relevant_docs = filtered

        context, focused_on = build_focused_context(relevant_docs)

        focused_docs = [
            d for d in relevant_docs
            if os.path.basename(d.metadata.get("source", "")) == focused_on
        ]
        focused_docs = deduplicate_chunks(focused_docs)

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
            for doc in focused_docs[:4]
        ]

        return ChatResponse(
            answer     = answer,
            sources    = sources,
            session_id = req.session_id,
            focused_on = focused_on,
        )

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ── List files ────────────────────────────────────────────────────────────────
@app.get("/files")
def list_files():
    return {"files": uploaded_docs}


# ── Reset ─────────────────────────────────────────────────────────────────────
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