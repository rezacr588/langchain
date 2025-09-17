"""
LangChain OpenRouter Starter Script

This script demonstrates:
1. OpenRouter LLM integration
2. Local embeddings with HuggingFace
3. FAISS vector store
4. RAG (Retrieval-Augmented Generation)
5. FastAPI deployment

Run this script to start a simple RAG API server.
"""

import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

# LangChain imports
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="LangChain RAG API", description="Simple RAG API using OpenRouter and local embeddings")

# Pydantic model for API requests
class QueryRequest(BaseModel):
    question: str

# Initialize LLM with OpenRouter
llm = ChatOpenAI(
    model=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
    temperature=0.2,
)

# Initialize local embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Sample text for demonstration (replace with your own documents)
sample_text = """
LangChain is a framework for developing applications powered by language models.
It provides components for building chatbots, question-answering systems, and more.
Key features include:
- Chains: Sequences of calls to LLMs or other utilities
- Agents: Systems that use LLMs to decide which actions to take
- Memory: Persisting state between calls
- Retrieval: Augmenting LLMs with external data sources

OpenRouter provides access to multiple AI models through a unified API.
It supports free models from various providers, making it cost-effective for learning and prototyping.
"""

# Text splitting
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=40
)
chunks = text_splitter.split_text(sample_text)

# Create FAISS vector store
vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# RAG prompt template
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "Use ONLY the provided context to answer the question. If the information is not in the context, say 'I don't know'. Keep answers concise and cite sources when possible."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

# Format documents function
def format_docs(docs):
    return "\n\n".join(
        f"[{i+1}] {doc.page_content[:500]}"
        for i, doc in enumerate(docs)
    )

# Build RAG chain
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | rag_prompt
    | llm
    | StrOutputParser()
)

# API endpoints
@app.get("/")
async def root():
    return {"message": "LangChain RAG API with OpenRouter", "status": "running"}

@app.post("/ask")
async def ask_question(request: QueryRequest):
    """
    Ask a question using RAG
    """
    try:
        answer = rag_chain.invoke(request.question)
        return {"answer": answer, "question": request.question}
    except Exception as e:
        return {"error": str(e), "question": request.question}

@app.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    return {"status": "healthy"}

# For local testing
if __name__ == "__main__":
    import uvicorn

    print("Starting LangChain RAG API server...")
    print("Make sure your .env file contains OPENAI_API_KEY and OPENAI_BASE_URL")
    print("Visit http://localhost:8000/docs for API documentation")

    # Test the chain locally
    test_question = "What is LangChain?"
    print(f"\nTesting RAG chain with question: '{test_question}'")
    try:
        test_answer = rag_chain.invoke(test_question)
        print(f"Answer: {test_answer}")
    except Exception as e:
        print(f"Error during test: {e}")

    print("\nStarting server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)