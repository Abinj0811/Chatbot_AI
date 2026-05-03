import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from embeddings.embedder import Embedder
from llm.generator import LLMGenerator
from rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

# Global reference to pipeline
rag_pipeline: Optional[RAGPipeline] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load the index
    global rag_pipeline
    logger.info("Starting API server, loading RAG pipeline...")
    
    try:
        embedder = Embedder()
        generator = LLMGenerator()
        rag_pipeline = RAGPipeline(embedder, generator)
        
        loaded = rag_pipeline.load_existing_index()
        if not loaded:
            logger.warning("No FAISS index found on disk. Ensure you have ingested documents first.")
        else:
            logger.info("FAISS index loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize RAG pipeline: {e}")
        
    yield
    # Shutdown: cleanup if needed
    rag_pipeline = None

app = FastAPI(
    title="HR Policy Assistant API",
    description="API for querying the HR Policy RAG Model",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    answer: str

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    if not rag_pipeline or not rag_pipeline.retriever:
        raise HTTPException(status_code=500, detail="The RAG index is not loaded. Please ingest documents first.")
        
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
        
    try:
        answer = rag_pipeline.query(request.query)
        return ChatResponse(answer=answer)
    except Exception as e:
        logger.error(f"Error during query processing: {e}")
        raise HTTPException(status_code=500, detail="Internal server error while processing query.")
