import logging
from ingestion.pdf_parser import extract_text
from ingestion.chunker import chunk_text
from embeddings.embedder import Embedder
from rag.retriever import Retriever
from llm.generator import LLMGenerator
from typing import Optional, Union
from io import BytesIO

logger = logging.getLogger(__name__)

class RAGPipeline:
    def __init__(self, embedder: Embedder, generator: LLMGenerator):
        self.embedder = embedder
        self.generator = generator
        self.retriever: Optional[Retriever] = None
        
    def load_existing_index(self) -> bool:
        index, chunks = self.embedder.load_index()
        if index and chunks:
            self.retriever = Retriever(self.embedder, index, chunks)
            return True
        return False

    def clear_index(self) -> None:
        """Clear the current in-memory index and delete saved files from disk."""
        import os
        from config.settings import settings
        self.retriever = None
        if os.path.exists(settings.INDEX_PATH):
            os.remove(settings.INDEX_PATH)
            logger.info(f"Deleted old index file: {settings.INDEX_PATH}")
        chunks_path = settings.INDEX_PATH + ".json"
        if os.path.exists(chunks_path):
            os.remove(chunks_path)
            logger.info(f"Deleted old chunks file: {chunks_path}")

    def process_document(self, pdf_source: Union[str, BytesIO]) -> None:
        logger.info(f"Processing document...")
        text = extract_text(pdf_source)
        if not text:
            raise ValueError("Could not extract text from document.")
            
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("Could not chunk text.")
            
        if self.retriever is None:
            self.load_existing_index()

        if self.retriever and self.retriever.index:
            # Append to existing index
            self.embedder.add_to_index(self.retriever.index, chunks)
            self.retriever.chunks.extend(chunks)
            self.embedder.save_index(self.retriever.index, self.retriever.chunks)
        else:
            # Create a new index
            index, embeddings = self.embedder.create_index(chunks)
            self.embedder.save_index(index, chunks)
            self.retriever = Retriever(self.embedder, index, chunks)
            
        logger.info("Document processing complete.")

    def query(self, question: str) -> str:
        if not self.retriever:
            return "Please process a document or load an index first."
            
        logger.info(f"Querying: {question}")
        retrieved_chunks = self.retriever.retrieve(question)
        
        if not retrieved_chunks:
            return "Could not find relevant information in the document."

        context = "\n".join(retrieved_chunks)
        return self.generator.generate_answer(question, context)