"""Backward-compatible re-export of Procrastinate app and jobs."""
from worker.queue import app, ingest_document_job, ingest_web_url_job

__all__ = ["app", "ingest_document_job", "ingest_web_url_job"]
