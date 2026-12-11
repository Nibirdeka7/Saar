import asyncio
import io
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from docx import Document
from pypdf import PdfReader

from app.aws import answer, embed, read_object, vision_describe
from app.config import settings
from app.db import audit, connection
from app.mongo import upsert_document_artifact
from app.neo4j_db import upsert_document_graph
from app.vector import upsert as pinecone_upsert

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("prodRag.worker")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def parse(blob: bytes, suffix: str) -> List[Tuple[int, str]]:
    suffix = suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(blob))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix == ".docx":
        doc = Document(io.BytesIO(blob))
        return [(1, "\n".join(p.text for p in doc.paragraphs))]
    if suffix in IMAGE_SUFFIXES:
        extracted = vision_describe(blob, suffix.lstrip("."))
        return [(1, extracted)]
    return [(1, blob.decode("utf-8", errors="replace"))]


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


def _extract_graph_and_artifacts(title: str, full_text: str) -> Dict[str, Any]:
    """Extract summary, study guide, and Knowledge Graph nodes/edges using Bedrock with deterministic fallback."""
    snippet = full_text[:6000]
    summary = ""
    study_guide = ""
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []

    try:
        raw_summary = answer(
            f"Provide a concise 3-sentence executive summary of '{title}'.",
            snippet,
            [],
        )
        summary = raw_summary.strip()
    except Exception:
        summary = snippet[:320].strip()

    try:
        raw_guide = answer(
            f"Create a brief 3-bullet study guide of key rules, policies, or entities in '{title}'.",
            snippet,
            [],
        )
        study_guide = raw_guide.strip()
    except Exception:
        study_guide = ""

    # Try LLM JSON entity/relationship extraction
    try:
        graph_prompt = (
            "Extract up to 10 key entities and relationships from the text below. "
            'Return ONLY valid JSON: {"nodes": [{"id": "short_id", "label": "Name", "type": "Policy|System|Role|Concept"}], '
            '"edges": [{"source": "short_id", "target": "short_id", "label": "REL_NAME"}]}.'
        )
        raw_json = answer(graph_prompt, snippet, [])
        m = re.search(r"\{[\s\S]*\}", raw_json)
        if m:
            parsed = json.loads(m.group(0))
            nodes = [
                {"id": str(n["id"]), "label": str(n.get("label", n["id"])), "type": str(n.get("type", "Concept"))}
                for n in parsed.get("nodes", [])
                if isinstance(n, dict) and n.get("id")
            ]
            node_ids = {n["id"] for n in nodes}
            edges = [
                {"source": str(e["source"]), "target": str(e["target"]), "label": str(e.get("label", "RELATED_TO"))}
                for e in parsed.get("edges", [])
                if isinstance(e, dict) and e.get("source") in node_ids and e.get("target") in node_ids
            ]
    except Exception:
        pass

    # Deterministic fallback if LLM extraction returned empty
    if not nodes:
        doc_node_id = re.sub(r"[^a-zA-Z0-9_-]", "_", title)[:32] or "document"
        nodes.append({"id": doc_node_id, "label": title, "type": "Document"})
        codes = list(dict.fromkeys(re.findall(r"\b[A-Z]{2,6}-\d{2,5}\b", full_text)))[:8]
        for code in codes:
            nodes.append({"id": code, "label": code, "type": "Policy"})
            edges.append({"source": doc_node_id, "target": code, "label": "DEFINES"})

    return {
        "summary": summary,
        "study_guide": study_guide,
        "visual_graph": {"nodes": nodes, "edges": edges},
    }


def _run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def process_s3_key(key: str):
    s = settings()
    with connection() as conn:
        doc = conn.execute("SELECT * FROM documents WHERE s3_key=%s FOR UPDATE", (key,)).fetchone()
        if not doc or doc["status"] == "ready":
            return
        if doc["status"] not in ("pending", "failed"):
            return
        conn.execute("UPDATE documents SET status='processing' WHERE id=%s", (doc["id"],))

    project_id = doc.get("project_id") or "default"
    suffix = Path(key).suffix.lower()
    file_type = "image" if suffix in IMAGE_SUFFIXES else "document"

    try:
        blob = read_object(key)
        if suffix == ".pdf" and not blob.startswith(b"%PDF"):
            raise ValueError("Invalid PDF")

        pages = parse(blob, suffix)

        parent_records = []
        child_records = []
        vectors = []
        parent_idx = 0
        child_idx = 0
        all_cleaned_pages = []

        for page_num, raw_text in pages:
            cleaned = clean_text(raw_text)
            if not cleaned:
                continue
            all_cleaned_pages.append(cleaned)

            for parent_text in make_chunks(cleaned, s.parent_chunk_size, s.parent_chunk_overlap):
                parent_idx += 1
                pid = f"{doc['id']}:p{parent_idx}"
                section = guess_section(parent_text)

                parent_records.append({
                    "parent_id": pid,
                    "document_id": str(doc["id"]),
                    "tenant_id": doc["tenant_id"],
                    "project_id": project_id,
                    "title": doc["title"],
                    "page_number": page_num,
                    "section": section,
                    "content": parent_text,
                })

                for child_text in make_chunks(parent_text, s.child_chunk_size, s.child_chunk_overlap):
                    child_idx += 1
                    cid = f"{doc['id']}:{doc['current_version']}:{child_idx}"
                    vec = embed(child_text)
                    child_records.append({
                        "chunk_id": cid,
                        "parent_id": pid,
                        "document_id": str(doc["id"]),
                        "tenant_id": doc["tenant_id"],
                        "project_id": project_id,
                        "owner_sub": doc["owner_sub"],
                        "allowed_groups": list(doc["allowed_groups"]),
                        "title": doc["title"],
                        "page_number": page_num,
                        "section": section,
                        "content": child_text,
                        "embedding": "[" + ",".join(f"{x:.8f}" for x in vec) + "]",
                    })
                    vectors.append({
                        "id": cid,
                        "values": vec,
                        "metadata": {
                            "parent_id": pid,
                            "document_id": str(doc["id"]),
                            "tenant": doc["tenant_id"],
                            "project_id": project_id,
                            "groups": doc["allowed_groups"],
                            "title": doc["title"],
                            "page": page_num,
                            "section": section,
                            "text": child_text,
                            "owner_sub": doc["owner_sub"],
                            "allowed_groups": doc["allowed_groups"],
                        },
                    })

        if not parent_records or not vectors:
            raise ValueError("No extractable text found in document")

        # Persist parent chunks & pgvector child chunks in PostgreSQL (purge stale versions first)
        with connection() as conn:
            conn.execute("DELETE FROM parent_chunks WHERE document_id = %s", (str(doc["id"]),))
            conn.execute("DELETE FROM child_chunks WHERE document_id = %s", (str(doc["id"]),))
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
                       (chunk_id, parent_id, document_id, tenant_id, project_id, owner_sub, allowed_groups,
                        title, page_number, section, content, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                       ON CONFLICT (chunk_id) DO UPDATE SET
                           content = EXCLUDED.content,
                           embedding = EXCLUDED.embedding""",
                    (
                        c["chunk_id"], c["parent_id"], c["document_id"], c["tenant_id"],
                        c["project_id"], c["owner_sub"], c["allowed_groups"],
                        c["title"], c["page_number"], c["section"], c["content"], c["embedding"],
                    ),
                )

        # Upsert child vectors to Pinecone if configured
        if s.pinecone_api_key.strip():
            for i in range(0, len(vectors), 50):
                pinecone_upsert(doc["tenant_id"], vectors[i : i + 50])

        # Extract Knowledge Graph + Summary/Study Guide -> Neo4j + MongoDB
        full_text = "\n\n".join(all_cleaned_pages)
        artifacts = _extract_graph_and_artifacts(doc["title"], full_text)
        vg = artifacts["visual_graph"]
        _run_async(
            upsert_document_graph(
                tenant_id=doc["tenant_id"],
                project_id=project_id,
                document_id=str(doc["id"]),
                owner_sub=doc["owner_sub"],
                allowed_groups=list(doc["allowed_groups"]),
                nodes=vg["nodes"],
                edges=vg["edges"],
            )
        )
        _run_async(
            upsert_document_artifact(
                document_id=str(doc["id"]),
                tenant_id=doc["tenant_id"],
                project_id=project_id,
                title=doc["title"],
                file_type=file_type,
                status="ready",
                summary=artifacts["summary"],
                study_guide=artifacts["study_guide"],
                visual_graph=vg,
            )
        )

        with connection() as conn:
            conn.execute("UPDATE documents SET status='ready', file_type=%s WHERE id=%s", (file_type, doc["id"]))
            audit(conn, doc["owner_sub"], doc["tenant_id"], "ingest_ready", {
                "document_id": str(doc["id"]),
                "project_id": project_id,
                "parent_chunks": len(parent_records),
                "child_vectors": len(vectors),
                "graph_nodes": len(vg["nodes"]),
            })
        log.info(
            "Ingested document %s (project=%s): parents=%d children=%d graph_nodes=%d",
            doc["id"], project_id, len(parent_records), len(vectors), len(vg["nodes"]),
        )

    except Exception:
        log.exception("Ingestion failed for key %s", key)
        with connection() as conn:
            conn.execute("UPDATE documents SET status='failed' WHERE id=%s", (doc["id"],))
        raise
