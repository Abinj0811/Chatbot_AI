import re
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import settings

logger = logging.getLogger(__name__)

# ── Regex patterns for HR policy document structure ───────────────────────────
# Matches headings like: "1. Leave Policy", "2.3 Notice Period", "TRAVEL POLICY"
_SECTION_HEADING_RE = re.compile(
    r"(?m)^(?:"
    r"\d+[\.\d]*\s+[A-Z][^\n]{3,60}"   # Numbered: "1. Leave Policy"
    r"|[A-Z][A-Z\s]{4,60}(?:\n|$)"      # ALL-CAPS headings
    r"|#{1,3}\s+.+$"                     # Markdown headings (# ## ###)
    r")"
)

# Table blocks injected by pdf_parser
_TABLE_BLOCK_RE = re.compile(r"\[TABLE\].*?\[/TABLE\]", re.DOTALL)


def _split_by_sections(text: str) -> list[dict]:
    """
    Split text into sections based on detected headings.
    Returns list of dicts: {"heading": str, "content": str}
    """
    matches = list(_SECTION_HEADING_RE.finditer(text))

    if not matches:
        return [{"heading": "Document", "content": text}]

    sections = []
    for i, match in enumerate(matches):
        heading = match.group(0).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if content:
            sections.append({"heading": heading, "content": content})

    # Capture text before the first heading
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.insert(0, {"heading": "Introduction", "content": preamble})

    return sections


def _extract_tables(content: str) -> tuple[list[str], str]:
    """Pull TABLE blocks out of content; return (table_chunks, remaining_text)."""
    tables = _TABLE_BLOCK_RE.findall(content)
    remaining = _TABLE_BLOCK_RE.sub("", content).strip()
    return tables, remaining


def _recursive_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def chunk_text(text: str) -> list[str]:
    """
    Hybrid structural + recursive chunking strategy for HR policy PDFs.

    Pipeline:
    1. Split by section headings (preserves policy context per chunk).
    2. Within each section, isolate TABLE blocks as atomic chunks.
    3. Recursively split the remaining prose if it exceeds chunk_size.
    4. Prepend the section heading to every chunk for retrieval context.

    This ensures:
    - Tables are never split mid-row.
    - Each chunk carries its section heading (e.g. "Leave Policy") for
      better semantic relevance during retrieval.
    - Overlap only applied to prose, not tables.
    """
    if not text:
        return []

    chunk_size = settings.CHUNK_SIZE        # default 800
    chunk_overlap = settings.CHUNK_OVERLAP  # default 150

    final_chunks: list[str] = []

    sections = _split_by_sections(text)
    logger.info(f"Detected {len(sections)} sections in document.")

    for section in sections:
        heading = section["heading"]
        content = section["content"]

        # ── Extract tables as standalone chunks ───────────────────────────
        table_blocks, prose = _extract_tables(content)

        for table in table_blocks:
            # Keep the table as a single atomic chunk with section context
            table_chunk = f"{heading}\n\n{table.strip()}"
            # If table itself is huge, still add it whole (tables must not split)
            final_chunks.append(table_chunk)

        # ── Split prose recursively ───────────────────────────────────────
        if prose:
            if len(prose) <= chunk_size:
                final_chunks.append(f"{heading}\n\n{prose}")
            else:
                sub_chunks = _recursive_split(prose, chunk_size, chunk_overlap)
                for chunk in sub_chunks:
                    final_chunks.append(f"{heading}\n\n{chunk}")

    logger.info(f"Created {len(final_chunks)} chunks from document.")
    return final_chunks