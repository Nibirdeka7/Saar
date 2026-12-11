import uuid
from app.db import connection
from app.config import settings


def history(tenant: str, conversation_id: uuid.UUID, project_id: str = "default"):
    with connection() as conn:
        rows = conn.execute(
            """SELECT role, content FROM (
                SELECT id, role, content, created_at FROM chat_messages
                WHERE tenant_id=%s AND conversation_id=%s AND (project_id=%s OR project_id='default')
                ORDER BY id DESC LIMIT %s
            ) recent ORDER BY id ASC""",
            (tenant, conversation_id, project_id, settings().memory_turns * 2),
        ).fetchall()
    return rows


def save_turn(
    tenant: str,
    conversation_id: uuid.UUID,
    question: str,
    response: str,
    project_id: str = "default",
    thinking: str = "",
):
    with connection() as conn:
        conn.execute(
            """INSERT INTO chat_messages(tenant_id, project_id, conversation_id, role, content, thinking)
               VALUES (%s, %s, %s, 'user', %s, ''), (%s, %s, %s, 'assistant', %s, %s)""",
            (tenant, project_id, conversation_id, question, tenant, project_id, conversation_id, response, thinking),
        )


def list_messages(tenant: str, conversation_id: uuid.UUID):
    with connection() as conn:
        return conn.execute(
            """SELECT role, content, thinking, created_at FROM chat_messages
               WHERE tenant_id=%s AND conversation_id=%s ORDER BY id ASC LIMIT 100""",
            (tenant, conversation_id),
        ).fetchall()
