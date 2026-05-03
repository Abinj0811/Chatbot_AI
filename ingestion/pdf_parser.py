import pdfplumber
import logging
from typing import Optional, Union
from io import BytesIO

logger = logging.getLogger(__name__)


def _table_to_markdown(table: list[list]) -> str:
    """Convert a pdfplumber table (list of rows) to a Markdown table string."""
    if not table or not table[0]:
        return ""

    # Normalize cells
    def clean(cell):
        return str(cell).strip().replace("\n", " ") if cell is not None else ""

    rows = [[clean(cell) for cell in row] for row in table]

    # Build markdown
    header = rows[0]
    divider = ["---"] * len(header)
    body = rows[1:]

    lines = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(divider) + " |")
    for row in body:
        # Pad row if shorter than header
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded) + " |")

    return "\n".join(lines)


def extract_text(pdf_source: Union[str, BytesIO]) -> Optional[str]:
    """
    Extract text and tables from a PDF file path or file-like object.

    Strategy:
    - Per page, extract tables first and record their bounding boxes.
    - Extract plain text while masking table regions to avoid double-extraction.
    - Inline tables as Markdown blocks right after the text above them.
    - Prefix each page with a clear page marker for downstream chunking.
    """
    full_text = ""
    try:
        with pdfplumber.open(pdf_source) as pdf:
            total_pages = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):

                page_content = f"\n\n--- Page {page_num} ---\n"

                # ── 1. Extract tables ──────────────────────────────────────
                tables = page.find_tables()
                table_bboxes = []
                table_markdowns = []

                for table_obj in tables:
                    data = table_obj.extract()
                    if data:
                        md = _table_to_markdown(data)
                        if md:
                            table_markdowns.append((table_obj.bbox, md))
                            table_bboxes.append(table_obj.bbox)

                # ── 2. Extract text, excluding table regions ───────────────
                if table_bboxes:
                    # Crop away table areas so pdfplumber doesn't re-read them
                    cropped = page
                    for bbox in table_bboxes:
                        try:
                            # Build the "outside table" crop: keep everything
                            # above + below each table bbox
                            x0, y0, x1, y1 = bbox
                            # We'll filter words instead (more robust)
                            pass
                        except Exception:
                            pass

                    # Filter words not inside any table bbox
                    words = page.extract_words()
                    filtered_words = []
                    for word in words:
                        wx0, wy0, wx1, wy1 = (
                            word["x0"], word["top"], word["x1"], word["bottom"]
                        )
                        in_table = any(
                            bx0 <= wx0 and wy0 >= by0 and wx1 <= bx1 and wy1 <= by1
                            for bx0, by0, bx1, by1 in table_bboxes
                        )
                        if not in_table:
                            filtered_words.append(word["text"])
                    plain_text = " ".join(filtered_words).strip()
                else:
                    plain_text = page.extract_text() or ""

                page_content += plain_text.strip()

                # ── 3. Append tables as Markdown blocks ────────────────────
                for _bbox, md in table_markdowns:
                    page_content += f"\n\n[TABLE]\n{md}\n[/TABLE]\n"

                full_text += page_content

        logger.info(f"Extracted text from PDF ({total_pages} pages).")
        return full_text.strip()

    except Exception as e:
        logger.error(f"Error parsing PDF: {e}")
        return None