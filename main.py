import logging
import argparse
import sys
from pathlib import Path
from rag.pipeline import RAGPipeline
from embeddings.embedder import Embedder
from llm.generator import LLMGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Suppress verbose HTTP logs from HuggingFace and OpenAI/Groq
logging.getLogger("httpx").setLevel(logging.WARNING)

BANNER = """
╔══════════════════════════════════════════════════════╗
║           HR Policy Assistant  🤖                    ║
║  Ask about: leave, notice period, travel, health     ║
║  check, office timings, separation & more.           ║
║  Type  'exit' or 'quit'  to stop.                    ║
╚══════════════════════════════════════════════════════╝
"""


def build_pipeline() -> RAGPipeline:
    try:
        embedder = Embedder()
        generator = LLMGenerator()
        return RAGPipeline(embedder, generator)
    except Exception as e:
        logger.error(f"Failed to initialise pipeline: {e}")
        sys.exit(1)


def get_pdfs_from_folder(folder: str) -> list[Path]:
    """Return all .pdf files found in the given folder (non-recursive)."""
    folder_path = Path(folder)

    if not folder_path.exists():
        print(f"❌ Folder not found: {folder}")
        sys.exit(1)

    if not folder_path.is_dir():
        print(f"❌ '{folder}' is a file, not a folder.")
        sys.exit(1)

    pdf_files = sorted(folder_path.glob("*.pdf"))

    if not pdf_files:
        print(f"❌ No PDF files found in: {folder}")
        sys.exit(1)

    return pdf_files


# ── Sub-command: ingest ────────────────────────────────────────────────────────

def cmd_ingest(args):
    """
    Scan a folder for PDFs, process them all, and save the FAISS index.
    Run once on setup, or again whenever policies are updated.

    Usage:
        python main.py ingest --folder policies/
    """
    pdf_files = get_pdfs_from_folder(args.folder)

    print(f"\n📂 Found {len(pdf_files)} PDF(s) in '{args.folder}':")
    for f in pdf_files:
        print(f"   • {f.name}")

    rag = build_pipeline()
    
    # Clear existing index to avoid duplicate chunks on re-ingestion
    rag.clear_index()

    for pdf_path in pdf_files:
        print(f"\n⏳ Ingesting: {pdf_path.name}")
        try:
            rag.process_document(str(pdf_path))
            print(f"✅ Done: {pdf_path.name}")
        except Exception as e:
            logger.error(f"Failed to process {pdf_path.name}: {e}")
            print(f"❌ Error processing {pdf_path.name}: {e}")
            sys.exit(1)

    print("\n✅ All documents ingested. Index saved to disk.")
    print("   You can now run:  python main.py query")


# ── Sub-command: query ─────────────────────────────────────────────────────────

def cmd_query(args):
    """
    Load the saved FAISS index and start the interactive Q&A loop.

    Usage:
        python main.py query
    """
    rag = build_pipeline()

    print("\n⏳ Loading index from disk...")
    loaded = rag.load_existing_index()
    if not loaded:
        print(
            "\n❌ No index found on disk.\n"
            "   Ingest your policy PDFs first:\n"
            "   python main.py ingest --folder policies/"
        )
        sys.exit(1)

    print("✅ Index loaded.\n")
    print(BANNER)

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit", "bye"}:
            print("Goodbye!")
            break

        try:
            answer = rag.query(question)
            print(f"\n🤖 Assistant: {answer}\n")
        except Exception as e:
            logger.error(f"Query failed: {e}")
            print("⚠️  Something went wrong. Please try again.\n")


# ── Sub-command: serve ─────────────────────────────────────────────────────────

def cmd_serve(args):
    """
    Launch the FastAPI server using Uvicorn.
    """
    import uvicorn
    print(f"\n🚀 Starting API server on http://{args.host}:{args.port}")
    uvicorn.run("api.server:app", host=args.host, port=args.port, reload=args.reload)


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="HR Policy Assistant — RAG Chatbot",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ingest
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Scan a folder for PDFs, build and save the FAISS index (run once).",
    )
    ingest_parser.add_argument(
        "--folder",
        type=str,
        required=True,
        help="Path to folder containing policy PDF files. E.g. --folder policies/",
    )

    # query
    subparsers.add_parser(
        "query",
        help="Load saved index and start interactive Q&A (no PDF needed).",
    )

    # serve
    serve_parser = subparsers.add_parser(
        "serve",
        help="Launch the FastAPI backend server.",
    )
    serve_parser.add_argument("--host", type=str, default="127.0.0.1", help="Host IP address")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    serve_parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)
    elif args.command == "serve":
        cmd_serve(args)


if __name__ == "__main__":
    main()