from typing import List,TypedDict
from llama_index.core import ChatPromptTemplate
import numpy as np
from numpy.linalg import norm
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings,ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pymongo import MongoClient
from langgraph.graph import StateGraph,START,END
docs=(PyPDFLoader("documents/book1.pdf").load()+PyPDFLoader("documents/book2.pdf").load()+PyPDFLoader("documents/book3.pdf").load())
print(f"Loaded {len(docs)} pages")
chunks=RecursiveCharacterTextSplitter(chunk_size=900,chunk_overlap=150).split_documents(docs)

for d in chunks:
    d.page_content=d.page_content.encode("utf-8","ignore").decode("utf-8","ignore")
print(f"Created {len(chunks)} chunks")
mongo_uri="mongodb://localhost:27017/"
db_name="rag_db"
collection_name="documents"
client=MongoClient(mongo_uri)
db=client[db_name]
collection=db[collection_name]
collection.delete_many({})
embeddings=OllamaEmbeddings(model="nomic-embed-text:latest")
print("Generating embeddings and storing in MongoDB...")
for i,chunk in enumerate(chunks):
    embedding_vector=embeddings.embed_query(chunk.page_content)
    doc_dict={"chunk_id":i,"text":chunk.page_content,"embedding":embedding_vector}
    collection.insert_one(doc_dict)
    if (i+1)%10==0:
        print(f"Processed {i+1}/{len(chunks)} chunks")
print("All chunks processed and stored in MongoDB.")
def cosine_similarity(vec1,vec2):
    veca=np.array(vec1)
    vecb=np.array(vec2)
    return np.dot(veca,vecb)/(norm(veca)*norm(vecb))
def retrieve_relevant_chunks(query,top_k=5):
    query_embeddings=embeddings.embed_query(query)
    all_docs=list(collection.find())
    if not all_docs:
        print("No documents found in MongoDB.")
        return []
    similaritis=[]
    for doc in all_docs:
        sim=cosine_similarity(query_embeddings,doc["embedding"])
        similaritis.append((sim,doc["text"]))
    similaritis.sort(key=lambda x:x[0],reverse=True)
    top_k=similaritis[:top_k]
    reults=[]
    for score,doc in top_k:
        reults.append(Document(page_content=doc["text"],metadata={
                "source": doc["metadata"]["source"],
                "page": doc["metadata"]["page"],
                "similarity_score": float(score)
            }))
    return reults
llm=ChatOllama(model="llama3.1:8b",temperature=0)

class State(TypedDict):
    query:str
    retrieved_chunks:List[Document]
    answer:str
def retrive(state:State)->State:
    q=state["query"]
    docs=retrieve_relevant_chunks(q,k=4)
    return {docs:docs}
prompt=ChatPromptTemplate.from_messages([ ("system", "Answer only from the context. If not in context, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}"),])
def genreate(state:State)->State:
    q=state["query"]
    docs=state["retrieved_chunks"]
    context="\n\n".join([d.page_content for d in docs])
    answer=llm(prompt.format(question=q,context=context))
    return {"answer":answer}
g=StateGraph()
g.add_node("retrieve",retrive)
g.add_node("generate",genreate)
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "generate")
g.add_edge("generate", END)
app = g.compile()
res=app.invoke({"query":"What is the main topic of the documents?","docs":[],"answer":""})


