"""
RAG Chatbot Backend — FastAPI wrapper around the LangGraph pipeline.

Run:
    python main.py

Expects:
    documents/book1.pdf, documents/book2.pdf, documents/book3.pdf
    relative to this file (or set DOCS_DIR env var).
"""

import os
import re
import json
import time
from typing import List, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="RAG Chatbot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config ─────────────────────────────────────────────────────────────────────
DOCS_DIR         = os.getenv("DOCS_DIR",         "documents")
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH",  "faiss_index")
EMBED_MODEL      = os.getenv("EMBED_MODEL",       "nomic-embed-text:latest")
LLM_MODEL        = os.getenv("LLM_MODEL",         "gpt-oss:20b-cloud")

# ── Helpers ────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.encode("utf-8", errors="ignore").decode("utf-8")
    text = re.sub(r"[\ud800-\udfff]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_json(text: str) -> dict:
    """Safely extract JSON from LLM output, handling markdown code blocks."""
    text = text.strip()
    # Handle ```json ... ``` or ``` ... ```
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            try:
                return json.loads(part)
            except Exception:
                continue
    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try finding first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    return {}


def embed_in_batches(chunks, embeddings, batch_size: int = 25):
    print(f"Embedding {len(chunks)} chunks in batches of {batch_size}...")
    for attempt in range(3):
        try:
            store = FAISS.from_documents(chunks[:batch_size], embeddings)
            print(f"✓ {min(batch_size, len(chunks))}/{len(chunks)}")
            break
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            time.sleep(3)
    else:
        raise RuntimeError("Failed to embed first batch after 3 attempts.")

    for i in range(batch_size, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        for attempt in range(3):
            try:
                store.add_documents(batch)
                print(f"✓ {min(i + batch_size, len(chunks))}/{len(chunks)}")
                time.sleep(0.3)
                break
            except Exception as e:
                print(f"Batch {i} attempt {attempt + 1} failed: {e}, retrying...")
                time.sleep(3)
    return store


# ── Startup: load / build vector store ────────────────────────────────────────
print("Loading documents…")
doc_paths = [
    os.path.join(DOCS_DIR, "book1.pdf"),
    os.path.join(DOCS_DIR, "book2.pdf"),
    os.path.join(DOCS_DIR, "book3.pdf"),
]

docs: List[Document] = []
for path in doc_paths:
    if os.path.exists(path):
        docs.extend(PyPDFLoader(path).load())
    else:
        print(f"  ⚠ skipping missing file: {path}")

chunks = RecursiveCharacterTextSplitter(
    chunk_size=600, chunk_overlap=150
).split_documents(docs)

for chunk in chunks:
    chunk.page_content = clean_text(chunk.page_content)

chunks = [c for c in chunks if c.page_content.strip()]
print(f"Total chunks: {len(chunks)}")

embeddings = OllamaEmbeddings(model=EMBED_MODEL)

if os.path.exists(FAISS_INDEX_PATH):
    print("Loading existing FAISS index…")
    vector_store = FAISS.load_local(
        FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
    )
    print("FAISS index loaded.")
elif chunks:
    vector_store = embed_in_batches(chunks, embeddings, batch_size=25)
    vector_store.save_local(FAISS_INDEX_PATH)
    print(f"FAISS index saved to '{FAISS_INDEX_PATH}'.")
else:
    vector_store = None
    print("⚠ No documents found — retrieval will not work.")

retriever = vector_store.as_retriever(search_kwargs={"k": 4}) if vector_store else None
llm = ChatOllama(model=LLM_MODEL, temperature=0)

# ── LangGraph State ────────────────────────────────────────────────────────────
class State(TypedDict):
    question: str
    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str]

# ── Prompts ────────────────────────────────────────────────────────────────────
decide_retrieval_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You decide whether retrieval is needed.\n"
        "Return ONLY a JSON object with one key: should_retrieve (boolean).\n"
        "Example: {{\"should_retrieve\": true}}\n\n"
        "Guidelines:\n"
        "- should_retrieve=true if answering requires specific facts from company documents.\n"
        "- should_retrieve=false for general explanations or definitions.\n"
        "- If unsure, use true.\n"
        "Return ONLY the JSON. No explanation.",
    ),
    ("human", "Question: {question}"),
])

direct_generation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only your general knowledge.\n"
        "If it requires specific company info, say: 'I don't know based on my general knowledge.'",
    ),
    ("human", "{question}"),
])

is_relevant_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are judging document relevance.\n"
        "Return ONLY a JSON object with one key: is_relevant (boolean).\n"
        "Example: {{\"is_relevant\": true}}\n\n"
        "A document is relevant if it discusses the same topic as the question.\n"
        "It does NOT need to contain the exact answer.\n"
        "Default to true when unsure.\n"
        "Return ONLY the JSON. No explanation.",
    ),
    ("human", "Question:\n{question}\n\nDocument:\n{document}"),
])

rag_generation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a business RAG chatbot.\n"
        "Answer the question based only on the provided CONTEXT.\n"
        "Do not mention that you are using a context.",
    ),
    ("human", "Question:\n{question}\n\nContext:\n{context}"),
])

issup_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You verify whether an ANSWER is supported by CONTEXT.\n"
        "Return ONLY a JSON object with keys: issup (string) and evidence (list of strings).\n"
        "Example: {{\"issup\": \"fully_supported\", \"evidence\": [\"quote 1\", \"quote 2\"]}}\n\n"
        "issup must be exactly one of: fully_supported, partially_supported, no_support.\n\n"
        "- fully_supported: every claim is explicitly in CONTEXT.\n"
        "- partially_supported: core facts are there but answer adds interpretation.\n"
        "- no_support: key claims are not in CONTEXT.\n\n"
        "evidence: up to 3 short quotes from CONTEXT that support the answer.\n"
        "Return ONLY the JSON. No explanation.",
    ),
    ("human", "Question:\n{question}\n\nAnswer:\n{answer}\n\nContext:\n{context}"),
])

# ── LangGraph nodes ────────────────────────────────────────────────────────────
def decide_retrieval(state: State):
    out = llm.invoke(decide_retrieval_prompt.format_messages(question=state["question"]))
    data = extract_json(out.content)
    should_retrieve = data.get("should_retrieve", True)
    if not isinstance(should_retrieve, bool):
        should_retrieve = str(should_retrieve).lower() != "false"
    print(f"[decide_retrieval] should_retrieve={should_retrieve}")
    return {"need_retrieval": should_retrieve}


def route_after_decide(state: State) -> Literal["generate_direct", "retrieve"]:
    return "retrieve" if state["need_retrieval"] else "generate_direct"


def generate_direct(state: State):
    out = llm.invoke(direct_generation_prompt.format_messages(question=state["question"]))
    print(f"[generate_direct] answer={out.content[:80]}…")
    return {"answer": out.content}


def retrieve(state: State):
    if retriever is None:
        print("[retrieve] no retriever available")
        return {"docs": []}
    docs = retriever.invoke(state["question"])
    print(f"[retrieve] found {len(docs)} docs")
    return {"docs": docs}


def is_relevant(state: State):
    relevant_docs: List[Document] = []
    for i, doc in enumerate(state.get("docs", [])):
        out = llm.invoke(is_relevant_prompt.format_messages(
            question=state["question"],
            document=doc.page_content,
        ))
        data = extract_json(out.content)
        relevant = data.get("is_relevant", True)
        if not isinstance(relevant, bool):
            relevant = str(relevant).lower() != "false"
        print(f"[is_relevant] doc {i+1} → {relevant}")
        if relevant:
            relevant_docs.append(doc)
    print(f"[is_relevant] {len(relevant_docs)}/{len(state.get('docs', []))} docs kept")
    return {"relevant_docs": relevant_docs}


def route_after_relevance(state: State) -> Literal["generate_from_context", "no_answer_found"]:
    if state.get("relevant_docs") and len(state["relevant_docs"]) > 0:
        return "generate_from_context"
    return "no_answer_found"


def generate_from_context(state: State):
    context = "\n\n---\n\n".join(
        [d.page_content for d in state.get("relevant_docs", [])]
    ).strip()
    if not context:
        return {"answer": "No answer found.", "context": ""}
    out = llm.invoke(rag_generation_prompt.format_messages(
        question=state["question"], context=context
    ))
    print(f"[generate_from_context] answer={out.content[:80]}…")
    return {"answer": out.content, "context": context}


def no_answer_found(state: State):
    print("[no_answer_found] no relevant docs found")
    return {"answer": "No answer found.", "context": ""}


def is_sup(state: State):
    out = llm.invoke(issup_prompt.format_messages(
        question=state["question"],
        answer=state.get("answer", ""),
        context=state.get("context", ""),
    ))
    data = extract_json(out.content)
    issup = data.get("issup", "partially_supported")
    if issup not in ("fully_supported", "partially_supported", "no_support"):
        issup = "partially_supported"
    evidence = data.get("evidence", [])
    if not isinstance(evidence, list):
        evidence = []
    print(f"[is_sup] issup={issup}, evidence count={len(evidence)}")
    return {"issup": issup, "evidence": evidence}


# ── Build graph ────────────────────────────────────────────────────────────────
g = StateGraph(State)

g.add_node("decide_retrieval",      decide_retrieval)
g.add_node("generate_direct",       generate_direct)
g.add_node("retrieve",              retrieve)
g.add_node("is_relevant",           is_relevant)
g.add_node("generate_from_context", generate_from_context)
g.add_node("no_answer_found",       no_answer_found)
g.add_node("is_sup",                is_sup)

g.add_edge(START, "decide_retrieval")
g.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {"generate_direct": "generate_direct", "retrieve": "retrieve"},
)
g.add_edge("generate_direct", END)
g.add_edge("retrieve", "is_relevant")
g.add_conditional_edges(
    "is_relevant",
    route_after_relevance,
    {
        "generate_from_context": "generate_from_context",
        "no_answer_found":       "no_answer_found",
    },
)
g.add_edge("no_answer_found",       END)
g.add_edge("generate_from_context", "is_sup")
g.add_edge("is_sup",                END)

rag_app = g.compile()

# ── Request / Response schemas ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    answer: str
    need_retrieval: bool
    docs_retrieved: int
    relevant_docs: int
    issup: str | None = None
    evidence: List[str] = []
    context_snippets: List[str] = []


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_loaded": len(chunks),
        "faiss_ready": vector_store is not None,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    print(f"\n{'='*50}")
    print(f"Question: {req.question}")
    try:
        result = rag_app.invoke({
            "question":      req.question,
            "docs":          [],
            "relevant_docs": [],
            "context":       "",
            "answer":        "",
            "issup":         "",
            "evidence":      [],
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    context_snippets = [
        d.page_content[:300] for d in result.get("relevant_docs", [])
    ]

    print(f"Final answer: {result.get('answer', '')[:80]}…")
    print(f"{'='*50}\n")

    return ChatResponse(
        answer=result.get("answer", ""),
        need_retrieval=result.get("need_retrieval", False),
        docs_retrieved=len(result.get("docs", [])),
        relevant_docs=len(result.get("relevant_docs", [])),
        issup=result.get("issup") or None,
        evidence=result.get("evidence", []),
        context_snippets=context_snippets,
    )


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000)