"""Stage 1 Verification Script: Postgres + pgvector, MongoDB Atlas, Neo4j AuraDB, and 4-Tier Bedrock Factory."""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.core.bedrock import (
    get_cheap_llm,
    get_complex_llm,
    get_decision_llm,
    get_embeddings,
    get_reasoning_llm,
    get_vision_llm,
)
from app.core.model_router import select_model_for_input
from app.db.mongo import verify_mongo
from app.db.neo4j_client import close_driver, verify_neo4j
from app.db.postgres import verify_postgres


async def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    s = settings()
    report = {}

    # 1. Postgres + pgvector
    if s.database_url.strip():
        try:
            report["postgres"] = verify_postgres()
        except Exception as exc:
            report["postgres"] = {"connected": False, "error": str(exc)}
    else:
        report["postgres"] = {"skipped": True, "reason": "DATABASE_URL not set"}

    # 2. MongoDB Atlas
    try:
        report["mongodb"] = await verify_mongo()
    except Exception as exc:
        report["mongodb"] = {"connected": False, "error": str(exc)}

    # 3. Neo4j AuraDB
    try:
        report["neo4j"] = await verify_neo4j()
    except Exception as exc:
        report["neo4j"] = {"connected": False, "error": str(exc)}
    finally:
        await close_driver()

    # 4. 4-Tier Bedrock Factory Initialization
    try:
        report["bedrock_factory"] = {
            "decision_llm": get_decision_llm().model_id,
            "cheap_llm": get_cheap_llm().model_id,
            "complex_llm": get_complex_llm().model_id,
            "reasoning_llm": get_reasoning_llm().model_id,
            "vision_llm": get_vision_llm().model_id,
            "embeddings": get_embeddings().model_id,
        }
        rubric = select_model_for_input("Compare SEC-402 and FIN-209 trade-offs.")
        report["model_router_sample"] = rubric.model_dump()
    except Exception as exc:
        report["bedrock_factory"] = {"error": str(exc)}

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
