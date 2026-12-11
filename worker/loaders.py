"""Multimodal Document, Web URL, and CSV Loaders for SAAR v3."""
from __future__ import annotations

import base64
import csv
import io
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import fitz  # PyMuPDF
import httpx
from bs4 import BeautifulSoup
from docx import Document
from langchain_core.messages import HumanMessage

from app.core.bedrock import get_vision_llm
from app.db.mongo import register_document

log = logging.getLogger("prodRag.loaders")

PUBLIC_DIR = Path("public")
IMAGES_DIR = PUBLIC_DIR / "images"
CHARTS_DIR = PUBLIC_DIR / "charts"
UPLOADS_DIR = PUBLIC_DIR / "uploads"
CSV_DIR = PUBLIC_DIR / "csv"

for _d in (IMAGES_DIR, CHARTS_DIR, UPLOADS_DIR, CSV_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def save_local_upload(project_id: str, doc_id: str, filename: str, content: bytes) -> Path:
    """Persist multipart upload locally under `public/uploads/{project_id}/`."""
    safe_proj = re.sub(r"[^a-zA-Z0-9_-]", "_", project_id or "default")
    safe_name = Path(filename).name
    target_dir = UPLOADS_DIR / safe_proj
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{doc_id}_{safe_name}"
    target.write_bytes(content)
    return target


async def save_csv_document(
    doc_id: str,
    tenant_id: str,
    project_id: str,
    user_id: str,
    filename: str,
    content: bytes,
) -> Dict[str, Any]:
    """Save CSV under `public/csv/{tenant_id}/{project_id}/{filename}` and register in MongoDB without pgvector."""
    safe_tenant = re.sub(r"[^a-zA-Z0-9_-]", "_", tenant_id or "default")
    safe_proj = re.sub(r"[^a-zA-Z0-9_-]", "_", project_id or "default")
    safe_name = Path(filename).name
    target_dir = CSV_DIR / safe_tenant / safe_proj
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / safe_name
    target.write_bytes(content)

    decoded = content.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(decoded))
    rows = list(reader)
    columns = rows[0] if rows else []
    row_count = max(len(rows) - 1, 0)

    record = await register_document(
        document_id=doc_id,
        tenant_id=tenant_id,
        project_id=project_id,
        user_id=user_id,
        title=safe_name,
        file_type="csv",
        status="completed",
        extra={
            "file_path": str(target),
            "column_metadata": {
                "columns": columns,
                "row_count": row_count,
            },
        },
    )
    return record


def _table_to_markdown(rows: List[List[Any]]) -> str:
    if not rows:
        return ""
    cleaned = [[str(cell or "").replace("\n", " ").strip() for cell in row] for row in rows]
    header = cleaned[0]
    if not header:
        return ""
    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in cleaned[1:]:
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def _summarize_image_with_vision(image_bytes: bytes, page_num: int) -> str:
    """Base64-encode an image and call get_vision_llm() for a concise factual summary."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    try:
        llm = get_vision_llm()
        msg = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        f"Describe this image from page {page_num} factually and concisely. "
                        "Extract any visible text, metrics, labels, or diagram relationships."
                    ),
                },
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": b64},
                },
            ]
        )
        resp = llm.invoke([msg])
        content = getattr(resp, "content", "")
        if isinstance(content, list):
            return "".join(b.get("text", "") for b in content if isinstance(b, dict)).strip()
        return str(content).strip()
    except Exception as exc:
        log.warning("Vision LLM unavailable for page %d image (%s); using fallback caption.", page_num, exc)
        return f"Embedded image on page {page_num} ({len(image_bytes)} bytes)."


def load_pdf_multimodal(
    source: bytes | str | Path,
    doc_id: str,
) -> Dict[str, Any]:
    """Extract page text, embedded images (with vision summaries), and Markdown tables using PyMuPDF."""
    if isinstance(source, (str, Path)):
        pdf = fitz.open(str(source))
    else:
        pdf = fitz.open(stream=source, filetype="pdf")

    pages: List[Tuple[int, str]] = []
    images: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    try:
        for page_idx in range(len(pdf)):
            page_num = page_idx + 1
            page = pdf[page_idx]
            text = page.get_text("text") or ""
            pages.append((page_num, text))

            # Extract embedded images
            for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
                xref = img_info[0]
                try:
                    base_img = pdf.extract_image(xref)
                    img_bytes = base_img.get("image")
                    if not img_bytes or len(img_bytes) < 512:
                        continue
                    fname = f"{doc_id}_p{page_num}_{img_idx}.png"
                    out_path = IMAGES_DIR / fname
                    out_path.write_bytes(img_bytes)
                    summary = _summarize_image_with_vision(img_bytes, page_num)
                    images.append({
                        "summary": summary,
                        "image_url": f"/static/images/{fname}",
                        "page": page_num,
                    })
                except Exception as exc:
                    log.debug("Skipping PDF image p%d #%d: %s", page_num, img_idx, exc)

            # Extract tables without LLM summarization
            try:
                finder = page.find_tables()
                for tbl in getattr(finder, "tables", []):
                    md = _table_to_markdown(tbl.extract())
                    if md.strip():
                        tables.append({
                            "content": md,
                            "page": page_num,
                            "chunk_type": "pdf_table",
                        })
            except Exception as exc:
                log.debug("Table extraction skipped on page %d: %s", page_num, exc)
    finally:
        pdf.close()

    return {
        "pages": pages,
        "images": images,
        "tables": tables,
    }


def strip_html_noise(html: str) -> str:
    """Parse HTML with BeautifulSoup, stripping script/style/noscript/svg/nav/footer & inline CSS noise."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()
    for tag in soup.find_all(True):
        if "style" in tag.attrs:
            del tag.attrs["style"]

    body = soup.body or soup
    raw_text = body.get_text(separator="\n")
    # Remove any lingering CSS-like blocks and collapse excess blank lines
    lines = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^[.#]?[a-zA-Z0-9_-]+\s*\{[^}]*\}$", stripped):
            continue
        lines.append(stripped)
    return "\n\n".join(lines)


def extract_text_from_web_page(url: str, timeout: float = 15.0) -> str:
    """Fetch a web URL via httpx and return clean body text free of HTML/CSS/script noise."""
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, headers={"User-Agent": "SAAR-Enterprise-AI/3.0"})
        resp.raise_for_status()
        return strip_html_noise(resp.text)


def load_text_document(source: bytes | str | Path, suffix: str) -> List[Tuple[int, str]]:
    """Load DOCX, MD, or TXT into [(page_num, text)]."""
    if isinstance(source, (str, Path)):
        blob = Path(source).read_bytes()
    else:
        blob = source

    ext = suffix.lower()
    if ext == ".docx":
        doc = Document(io.BytesIO(blob))
        return [(1, "\n".join(p.text for p in doc.paragraphs))]
    return [(1, blob.decode("utf-8", errors="replace"))]
