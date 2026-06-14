from typing import List, TypedDict
import time
import numpy as np
from numpy.linalg import norm

from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pymongo import MongoClient

from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os

load_dotenv()

# ── 1) Load PDFs ────────────────────────────────────────────────────────────
docs = (
    PyPDFLoader("documents/book1.pdf").load() +
    PyPDFLoader("documents/book2.pdf").load() +
    PyPDFLoader("documents/book3.pdf").load()
)
print(f"Loaded {len(docs)} pages")

# ── 2) Chunk ─────────────────────────────────────────────────────────────────
chunks = RecursiveCharacterTextSplitter(
    chunk_size=900, chunk_overlap=150
).split_documents(docs)

# ── 3) Clean text ────────────────────────────────────────────────────────────
for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

print(f"Created {len(chunks)} chunks")

# ── 4) Local MongoDB setup ───────────────────────────────────────────────────
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "rag_db"
COLLECTION_NAME = "documents"

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

# Clear existing data (optional - remove if you want to keep old data)
collection.delete_many({})

# ── 5) Ollama Embeddings ─────────────────────────────────────────────────────
embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")

# ── 6) Generate embeddings and store in MongoDB ──────────────────────────────
print("Generating embeddings and storing in MongoDB...")
print("This may take a few minutes...")

for i, chunk in enumerate(chunks):
    # Generate embedding for this chunk
    embedding_vector = embeddings.embed_query(chunk.page_content)
    
    # Store in MongoDB with embedding
    collection.insert_one({
        "chunk_id": i,
        "text": chunk.page_content,
        "embedding": embedding_vector,  # Store the 768-dimensional vector
        "metadata": {
            "source": chunk.metadata.get("source", ""),
            "page": chunk.metadata.get("page", 0)
        },
        "created_at": time.time()
    })
    
    # Progress indicator
    if (i + 1) % 10 == 0:
        print(f"Processed {i + 1}/{len(chunks)} chunks")

print(f"✅ Stored {collection.count_documents({})} documents with embeddings in MongoDB")

# ── 7) Cosine similarity function ────────────────────────────────────────────
def cosine_similarity(vec_a, vec_b):
    """Calculate cosine similarity between two vectors"""
    vec_a = np.array(vec_a)
    vec_b = np.array(vec_b)
    return np.dot(vec_a, vec_b) / (norm(vec_a) * norm(vec_b))

# ── 8) Custom retriever function ─────────────────────────────────────────────
def retrieve_similar_documents(query: str, k: int = 4) -> List[Document]:
    """
    Retrieve top k most similar documents to the query
    """
    # Generate embedding for the query
    query_embedding = embeddings.embed_query(query)
    
    # Get all documents from MongoDB
    all_docs = list(collection.find())
    
    if not all_docs:
        print("⚠️ No documents found in database!")
        return []
    
    # Calculate similarity for each document
    similarities = []
    for doc in all_docs:
        sim_score = cosine_similarity(query_embedding, doc["embedding"])
        similarities.append((sim_score, doc))
    
    # Sort by similarity (highest first) and get top k
    similarities.sort(reverse=True, key=lambda x: x[0])
    top_k = similarities[:k]
    
    # Convert to LangChain Document format
    results = []
    for score, doc in top_k:
        results.append(Document(
            page_content=doc["text"],
            metadata={
                "source": doc["metadata"]["source"],
                "page": doc["metadata"]["page"],
                "similarity_score": float(score)
            }
        ))
    
    print(f"Found {len(results)} similar documents")
    return results

# ── 9) Ollama LLM ────────────────────────────────────────────────────────────
llm = ChatOllama(model="llama3.1:8b", temperature=0)

# ── 10) LangGraph State + nodes ──────────────────────────────────────────────
class State(TypedDict):
    question: str
    docs: List[Document]
    answer: str

def retrieve(state: State) -> dict:
    """Retrieve relevant documents from MongoDB"""
    q = state["question"]
    docs = retrieve_similar_documents(q, k=4)
    return {"docs": docs}

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. If not in context, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}"),
])

def generate(state: State) -> dict:
    """Generate answer using retrieved documents"""
    context = "\n\n".join(d.page_content for d in state["docs"])
    out = (prompt | llm).invoke({
        "question": state["question"],
        "context": context,
    })
    return {"answer": out.content}

# ── 11) Build graph ──────────────────────────────────────────────────────────
g = StateGraph(State)
g.add_node("retrieve", retrieve)
g.add_node("generate", generate)
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "generate")
g.add_edge("generate", END)
app = g.compile()

# ── 12) Run ──────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Running RAG Query...")
print("="*70)

res = app.invoke({
    "question": "What is a transformer in deep learning?",
    "docs": [],
    "answer": "",
})

print("\n" + "="*70)
print("ANSWER:")
print("="*70)
print(res["answer"])
print("="*70)

# ── 13) Show retrieved documents (optional) ──────────────────────────────────
print("\nRetrieved Documents:")
for i, doc in enumerate(res["docs"], 1):
    print(f"\n{i}. Source: {doc.metadata['source']}, Page: {doc.metadata['page']}")
    print(f"   Similarity: {doc.metadata['similarity_score']:.4f}")
    print(f"   Preview: {doc.page_content[:200]}...")