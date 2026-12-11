"""Hierarchical Parent-Child Vector + BM25 + Knowledge Graph Ingestion Pipeline."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.aws import answer, embed, read_object, vision_describe
from app.config import settings
from app.db.mongo import upsert_document_artifact
from app.db.postgres import audit, connection
from worker.graph_builder import extract_graph_from_text, upsert_knowledge_graph
from worker.loaders import extract_text_from_web_page, load_pdf_multimodal, load_text_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("prodRag.worker")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def parse(blob: bytes, suffix: str) -> List[Tuple[int, str]]:
    suffix = suffix.lower()
    if suffix == ".pdf":
        return load_pdf_multimodal(blob, doc_id="sync")["pages"]
    if suffix in IMAGE_SUFFIXES:
        return [(1, vision_describe(blob, suffix.lstrip(".")))]
    return load_text_document(blob, suffix)


def clean_text(text: str) -> str:
    """Clean extracted text: fix hyphenated line-breaks, normalize whitespace, preserve paragraph boundaries."""
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned_paras = []
    for p in paragraphs:
        cleaned_p = re.sub(r"[ \t]+", " ", p).strip()
        if cleaned_p:
            cleaned_paras.append(cleaned_p)
    return "\n\n".join(cleaned_paras)


def guess_section(text: str) -> str:
    """Detect section heading or policy ID from chunk text."""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            return line.lstrip("#").strip()[:80]
        m = re.match(r"^(?:##?\s*|\d+\.|\bSection\b|\bPolicy\s*ID:?\b)\s*([^:\n]+)", line, re.IGNORECASE)
        if m:
            return line[:80]
    return ""


def make_chunks(text: str, size: int, overlap: int):
    """Generate text chunks with specified size and overlap."""
    if not text:
        return
    pos = 0
    text_len = len(text)
    while pos < text_len:
        chunk = text[pos : pos + size]
        yield chunk
        if pos + size >= text_len:
            break
        pos += size - overlap


def _build_parent_and_child_records(
    doc_id: str,
    tenant_id: str,
    project_id: str,
    user_id: str,
    acl_groups: List[str],
    title: str,
    version: int,
    pages: List[Tuple[int, str]],
    images: Optional[List[Dict[str, Any]]] = None,
    tables: Optional[List[Dict[str, Any]]] = None,
    embed_fn=embed,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Create parent chunks (1800 chars) and child/multimodal chunks (400 chars) linked by parent_chunk_id."""
    s = settings()
    parent_records: List[Dict[str, Any]] = []
    child_records: List[Dict[str, Any]] = []
    all_cleaned_pages: List[str] = []

    parent_idx = 0
    child_idx = 0
    first_parent_id = f"{doc_id}:p1"

    for page_num, raw_text in pages:
        cleaned = clean_text(raw_text)
        if not cleaned:
            continue
        all_cleaned_pages.append(cleaned)

        for parent_text in make_chunks(cleaned, s.parent_chunk_size, s.parent_chunk_overlap):
            parent_idx += 1
            pid = f"{doc_id}:p{parent_idx}"
            if parent_idx == 1:
                first_parent_id = pid
            section = guess_section(parent_text)

            parent_records.append({
                "parent_id": pid,
                "document_id": doc_id,
                "tenant_id": tenant_id,
                "project_id": project_id,
                "title": title,
                "page_number": page_num,
                "section": section,
                "content": parent_text,
            })

            for child_text in make_chunks(parent_text, s.child_chunk_size, s.child_chunk_overlap):
                child_idx += 1
                cid = f"{doc_id}:{version}:{child_idx}"
                vec = embed_fn(child_text)
                child_records.append({
                    "id": cid,
                    "parent_chunk_id": pid,
                    "document_id": doc_id,
                    "tenant_id": tenant_id,
                    "user_id": user_id,
                    "project_id": project_id,
                    "acl_groups": acl_groups,
                    "chunk_type": "child",
                    "content": child_text,
                    "image_url": "",
                    "embedding": "[" + ",".join(f"{x:.8f}" for x in vec) + "]",
                    "metadata": json.dumps({
                        "title": title,
                        "page_number": page_num,
                        "section": section,
                    }),
                })

    # Embed PDF image summaries
    for idx, img in enumerate(images or [], start=1):
        summary = (img.get("summary") or "").strip()
        if not summary:
            continue
        vec = embed_fn(summary)
        child_records.append({
            "id": f"{doc_id}:img:{idx}",
            "parent_chunk_id": first_parent_id,
            "document_id": doc_id,
            "tenant_id": tenant_id,
            "user_id": user_id,
            "project_id": project_id,
            "acl_groups": acl_groups,
            "chunk_type": "image_summary",
            "content": summary,
            "image_url": img.get("image_url", ""),
            "embedding": "[" + ",".join(f"{x:.8f}" for x in vec) + "]",
            "metadata": json.dumps({
                "title": title,
                "page_number": img.get("page", 1),
                "section": "Embedded Image",
            }),
        })

    # Embed PDF Markdown tables directly (no LLM summarization)
    for idx, tbl in enumerate(tables or [], start=1):
        tbl_text = (tbl.get("content") or "").strip()
        if not tbl_text:
            continue
        vec = embed_fn(tbl_text[:2000])
        child_records.append({
            "id": f"{doc_id}:tbl:{idx}",
            "parent_chunk_id": first_parent_id,
            "document_id": doc_id,
            "tenant_id": tenant_id,
            "user_id": user_id,
            "project_id": project_id,
            "acl_groups": acl_groups,
            "chunk_type": "pdf_table",
            "content": tbl_text,
            "image_url": "",
            "embedding": "[" + ",".join(f"{x:.8f}" for x in vec) + "]",
            "metadata": json.dumps({
                "title": title,
                "page_number": tbl.get("page", 1),
                "section": "Extracted Table",
            }),
        })

    return parent_records, child_records, "\n\n".join(all_cleaned_pages)


def _persist_chunks_pg(doc_id: str, parent_records: List[Dict[str, Any]], child_records: List[Dict[str, Any]]) -> None:
    with connection() as conn:
        conn.execute("DELETE FROM parent_chunks WHERE document_id = %s", (doc_id,))
        conn.execute("DELETE FROM child_chunks WHERE document_id = %s", (doc_id,))
        for p in parent_records:
            conn.execute(
                """INSERT INTO parent_chunks
                   (parent_id, document_id, tenant_id, project_id, title, page_number, section, content)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (parent_id) DO UPDATE SET
                       project_id = EXCLUDED.project_id,
                       content = EXCLUDED.content,
                       title = EXCLUDED.title,
                       page_number = EXCLUDED.page_number,
                       section = EXCLUDED.section""",
                (
                    p["parent_id"], p["document_id"], p["tenant_id"], p["project_id"],
                    p["title"], p["page_number"], p["section"], p["content"],
                ),
            )
        for c in child_records:
            conn.execute(
                """INSERT INTO child_chunks
                   (id, parent_chunk_id, document_id, tenant_id, user_id, project_id, acl_groups,
                    chunk_type, content, image_url, embedding, metadata)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb)
                   ON CONFLICT (id) DO UPDATE SET
                       content = EXCLUDED.content,
                       embedding = EXCLUDED.embedding,
                       metadata = EXCLUDED.metadata""",
                (
                    c["id"], c["parent_chunk_id"], c["document_id"], c["tenant_id"],
                    c["user_id"], c["project_id"], c["acl_groups"], c["chunk_type"],
                    c["content"], c["image_url"], c["embedding"], c["metadata"],
                ),
            )


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _generate_summary_and_guide(title: str, full_text: str) -> Tuple[str, str]:
    snippet = full_text[:6000]
    summary = snippet[:320].strip()
    study_guide = ""
    try:
        summary = answer(f"Provide a concise 3-sentence executive summary of '{title}'.", snippet, []).strip()
    except Exception:
        pass
    try:
        study_guide = answer(
            f"Create a brief 3-bullet study guide of key rules, policies, or entities in '{title}'.",
            snippet,
            [],
        ).strip()
    except Exception:
        pass
    return summary, study_guide


def ingest_document_from_bytes(
    doc_id: str,
    title: str,
    blob: bytes,
    suffix: str,
    tenant_id: str,
    user_id: str,
    project_id: str,
    acl_groups: List[str],
    version: int = 1,
) -> Dict[str, Any]:
    """Full multimodal ingestion: Parent/Child pgvector + BM25 + Neo4j Graph + MongoDB Artifacts."""
    ext = suffix.lower()
    images: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []

    if ext == ".pdf":
        if not blob.startswith(b"%PDF"):
            raise ValueError("Invalid PDF")
        pdf_res = load_pdf_multimodal(blob, doc_id=doc_id)
        pages = pdf_res["pages"]
        images = pdf_res["images"]
        tables = pdf_res["tables"]
        file_type = "pdf"
    elif ext in IMAGE_SUFFIXES:
        pages = [(1, vision_describe(blob, ext.lstrip(".")))]
        file_type = "image"
    else:
        pages = load_text_document(blob, ext)
        file_type = ext.lstrip(".") or "document"

    parent_records, child_records, full_text = _build_parent_and_child_records(
        doc_id=doc_id,
        tenant_id=tenant_id,
        project_id=project_id,
        user_id=user_id,
        acl_groups=acl_groups,
        title=title,
        version=version,
        pages=pages,
        images=images,
        tables=tables,
    )
    if not parent_records or not child_records:
        raise ValueError("No extractable text found in document")

    _persist_chunks_pg(doc_id, parent_records, child_records)

    graph_schema = extract_graph_from_text(full_text, title=title)
    vg = _run_async(
        upsert_knowledge_graph(
            tenant_id=tenant_id,
            user_id=user_id,
            project_id=project_id,
            doc_id=doc_id,
            schema=graph_schema,
            allowed_groups=acl_groups,
        )
    )
    summary, study_guide = _generate_summary_and_guide(title, full_text)
    _run_async(
        upsert_document_artifact(
            document_id=doc_id,
            tenant_id=tenant_id,
            project_id=project_id,
            title=title,
            file_type=file_type,
            status="completed",
            summary=summary,
            study_guide=study_guide,
            visual_graph=vg,
        )
    )
    return {
        "document_id": doc_id,
        "parent_chunks": len(parent_records),
        "child_chunks": len(child_records),
        "images": len(images),
        "tables": len(tables),
        "graph_nodes": len(vg.get("nodes", [])),
    }


def ingest_web_url(
    doc_id: str,
    url: str,
    tenant_id: str,
    user_id: str,
    project_id: str,
    acl_groups: List[str],
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """Fetch clean web text and run hierarchical vector + BM25 + Knowledge Graph ingestion."""
    clean_body = extract_text_from_web_page(url)
    if not clean_body.strip():
        raise ValueError(f"No readable text extracted from URL: {url}")
    doc_title = title or url
    parent_records, child_records, full_text = _build_parent_and_child_records(
        doc_id=doc_id,
        tenant_id=tenant_id,
        project_id=project_id,
        user_id=user_id,
        acl_groups=acl_groups,
        title=doc_title,
        version=1,
        pages=[(1, clean_body)],
    )
    _persist_chunks_pg(doc_id, parent_records, child_records)
    graph_schema = extract_graph_from_text(full_text, title=doc_title)
    vg = _run_async(
        upsert_knowledge_graph(
            tenant_id=tenant_id,
            user_id=user_id,
            project_id=project_id,
            doc_id=doc_id,
            schema=graph_schema,
            allowed_groups=acl_groups,
        )
    )
    summary, study_guide = _generate_summary_and_guide(doc_title, full_text)
    _run_async(
        upsert_document_artifact(
            document_id=doc_id,
            tenant_id=tenant_id,
            project_id=project_id,
            title=doc_title,
            file_type="web",
            status="completed",
            summary=summary,
            study_guide=study_guide,
            visual_graph=vg,
        )
    )
    return {
        "document_id": doc_id,
        "parent_chunks": len(parent_records),
        "child_chunks": len(child_records),
        "graph_nodes": len(vg.get("nodes", [])),
    }


def process_s3_key(key: str):
    """Process a document registered in Postgres `documents` (S3 or local fallback)."""
    with connection() as conn:
        doc = conn.execute("SELECT * FROM documents WHERE s3_key=%s FOR UPDATE", (key,)).fetchone()
        if not doc or doc["status"] == "ready":
            return
        if doc["status"] not in ("pending", "failed"):
            return
        conn.execute("UPDATE documents SET status='processing' WHERE id=%s", (doc["id"],))

    project_id = doc.get("project_id") or "default"
    suffix = Path(key).suffix.lower()

    try:
        blob = read_object(key)
        stats = ingest_document_from_bytes(
            doc_id=str(doc["id"]),
            title=doc["title"],
            blob=blob,
            suffix=suffix,
            tenant_id=doc["tenant_id"],
            user_id=doc["owner_sub"],
            project_id=project_id,
            acl_groups=list(doc["allowed_groups"]),
            version=doc["current_version"],
        )
        with connection() as conn:
            conn.execute("UPDATE documents SET status='ready' WHERE id=%s", (doc["id"],))
            audit(conn, doc["owner_sub"], doc["tenant_id"], "ingest_ready", stats, project_id=project_id)
        log.info("Ingested document %s: %s", doc["id"], stats)
    except Exception:
        log.exception("Ingestion failed for key %s", key)
        with connection() as conn:
            conn.execute("UPDATE documents SET status='failed' WHERE id=%s", (doc["id"],))
        raise
