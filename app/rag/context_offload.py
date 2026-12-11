"""Context Offloading Workspace & Guaranteed Post-Run Cleanup for SAAR v3."""
from __future__ import annotations

import json
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List


RAG_AGENT_ROOT = Path("public") / "rag_agent"


def _safe_segment(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", (value or "anon").strip()) or "anon"


class ContextOffloadWorkspace:
    """Scoped temporary workspace under `public/rag_agent/{user_id}/{run_id}/`."""

    def __init__(self, user_id: str, run_id: str, base_dir: Path = RAG_AGENT_ROOT):
        self.user_id = _safe_segment(user_id)
        self.run_id = _safe_segment(run_id)
        self.root = (base_dir / self.user_id / self.run_id).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._semantic_seq = 0
        self._graph_seq = 0

    def _resolve_scoped(self, filename: str) -> Path:
        if not filename or Path(filename).is_absolute():
            raise ValueError(f"Path traversal or absolute path blocked: {filename}")
        target = (self.root / filename).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"Path traversal blocked: {filename}")
        return target

    def write_semantic_result(self, query: str, sources: List[Dict[str, Any]], images: List[Dict[str, Any]]) -> str:
        self._semantic_seq += 1
        fname = f"semantic_{self._semantic_seq}.json"
        target = self._resolve_scoped(fname)
        payload = {
            "query": query,
            "sources": sources,
            "images": images,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return (
            f"Offloaded {len(sources)} passages and {len(images)} image summaries "
            f"for '{query}' to `{fname}`. Use `read_file('{fname}')` to inspect full evidence."
        )

    def write_graph_result(self, keywords: List[str], facts: List[str]) -> str:
        self._graph_seq += 1
        fname = f"graph_{self._graph_seq}.txt"
        target = self._resolve_scoped(fname)
        header = f"# Graph Query Keywords: {', '.join(keywords)}\n"
        body = "\n".join(facts) if facts else "(no matching graph relationships)"
        target.write_text(header + body, encoding="utf-8")
        return (
            f"Offloaded {len(facts)} graph facts for {keywords} to `{fname}`. "
            f"Use `read_file('{fname}')` to inspect."
        )

    def ls_files(self) -> List[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_file())

    def read_file(self, filename: str, start_line: int = 1, end_line: int = 200) -> str:
        target = self._resolve_scoped(filename)
        if not target.is_file():
            raise FileNotFoundError(f"File not found in workspace: {filename}")
        lines = target.read_text(encoding="utf-8").splitlines()
        s = max(start_line - 1, 0)
        e = min(end_line, len(lines))
        return "\n".join(lines[s:e])

    def grep_files(self, pattern: str) -> List[Dict[str, Any]]:
        regex = re.compile(pattern, re.IGNORECASE)
        matches: List[Dict[str, Any]] = []
        for fname in self.ls_files():
            target = self._resolve_scoped(fname)
            for idx, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
                if regex.search(line):
                    matches.append({"file": fname, "line": idx, "text": line.strip()})
        return matches

    def cleanup(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)


@asynccontextmanager
async def cleanup_rag_folder(user_id: str, run_id: str, base_dir: Path = RAG_AGENT_ROOT):
    """Async context manager guaranteeing workspace deletion in a `finally` block."""
    ws = ContextOffloadWorkspace(user_id=user_id, run_id=run_id, base_dir=base_dir)
    try:
        yield ws
    finally:
        ws.cleanup()
