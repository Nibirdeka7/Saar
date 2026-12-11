import uuid
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from app.auth import (
    principal,
    Principal,
    hash_password,
    verify_password,
    create_access_token,
    get_user_by_email,
    create_user,
    EMAIL_REGEX,
)
from app.aws import presign_upload, save_object
from app.config import settings
from app.db import connection, audit
from app.rag import chat
from app.guardrails import classify_input
from app.memory import history, save_turn, list_messages
from app.mongo import (
    append_chat_message,
    create_project as mongo_create_project,
    get_document_artifact,
    list_agent_sessions,
    list_projects as mongo_list_projects,
    save_agent_session,
)
from app.neo4j_db import get_project_visual_graph
from worker.ingest import process_s3_key

BASE = Path(__file__).resolve().parent
app = FastAPI(title='SAAR v3 — Agentic Multimodal & Graph RAG', docs_url='/api/docs')

origins = [o.strip() for o in settings().cors_origins.split(',') if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

app.mount('/static', StaticFiles(directory=BASE / 'static'), name='static')
templates = Jinja2Templates(directory=BASE / 'templates')


class Upload(BaseModel):
    filename: str = Field(min_length=1, max_length=180)
    project_id: str | None = None


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    conversation_id: uuid.UUID | None = None
    project_id: str | None = None
    use_reasoning: bool = False
    enable_web_search: bool = False


class Feedback(BaseModel):
    document_id: str | None = None
    rating: int = Field(ge=-1, le=1)
    note: str = Field(default='', max_length=500)


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default='', max_length=300)


class AgentSessionCreate(BaseModel):
    goal: str = Field(min_length=3, max_length=1000)
    project_id: str | None = None


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=120)
    password: str = Field(min_length=6, max_length=100)
    tenant: str = Field(default='demo-workspace', min_length=1, max_length=60)
    admin: bool = False


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=120)
    password: str = Field(min_length=1, max_length=100)


@app.post('/api/auth/register')
def register(body: RegisterRequest):
    email = body.email.strip().lower()
    if not EMAIL_REGEX.match(email):
        raise HTTPException(400, 'Invalid email address format')
    if len(body.password) < 6:
        raise HTTPException(400, 'Password must be at least 6 characters')

    role = 'admin' if body.admin else 'member'
    pwd_hash = hash_password(body.password)

    with connection() as conn:
        existing = get_user_by_email(conn, email)
        if existing:
            raise HTTPException(409, 'A user with this email already exists')
        user = create_user(conn, email, pwd_hash, body.tenant, role)
        audit(conn, email, body.tenant, 'user_registered', {'email': email, 'role': role})

    groups = ['workspace', role] if role == 'admin' else ['workspace']
    token = create_access_token({
        'sub': email,
        'uid': str(user['id']),
        'email': email,
        'tenant': user['tenant_id'],
        'role': role,
        'admin': role == 'admin',
        'groups': groups,
    })
    return {
        'token': token,
        'token_type': 'bearer',
        'user': {
            'id': str(user['id']),
            'email': email,
            'tenant': user['tenant_id'],
            'role': role,
            'admin': role == 'admin',
        }
    }


@app.post('/api/auth/login')
def login(body: LoginRequest):
    email = body.email.strip().lower()
    with connection() as conn:
        user = get_user_by_email(conn, email)
        if not user or not verify_password(body.password, user['password_hash']):
            raise HTTPException(401, 'Invalid email or password')
        role = user['role']
        audit(conn, email, user['tenant_id'], 'user_logged_in', {'email': email})

    groups = ['workspace', role] if role == 'admin' else ['workspace']
    token = create_access_token({
        'sub': email,
        'uid': str(user['id']),
        'email': email,
        'tenant': user['tenant_id'],
        'role': role,
        'admin': role == 'admin',
        'groups': groups,
    })
    return {
        'token': token,
        'token_type': 'bearer',
        'user': {
            'id': str(user['id']),
            'email': email,
            'tenant': user['tenant_id'],
            'role': role,
            'admin': role == 'admin',
        }
    }


@app.get('/api/auth/me')
def me(p: Principal = Depends(principal)):
    return {
        'email': p.email or p.subject,
        'tenant': p.tenant,
        'project_id': p.project_id,
        'admin': p.admin,
        'groups': list(p.groups),
        'subject': p.subject,
    }


@app.post('/api/auth/logout')
def logout():
    return {'status': 'ok', 'message': 'Logged out successfully'}


@app.get('/api/projects')
async def get_projects(p: Principal = Depends(principal)):
    items = await mongo_list_projects(p.tenant)
    return {'projects': items}


@app.post('/api/projects')
async def create_project_route(body: ProjectCreate, p: Principal = Depends(principal)):
    proj = await mongo_create_project(p.tenant, body.name, body.description)
    with connection() as conn:
        audit(conn, p.subject, p.tenant, 'project_created', {'project_id': proj['project_id'], 'name': proj['name']})
    return {'project': proj}


@app.get('/', response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse('index.html', {'request': request, 'region': settings().aws_region,
                                                     'mode': 'SAAR v3'})


@app.get('/health/live')
def live(): return {'status': 'alive'}


@app.get('/health/ready')
def ready():
    try:
        with connection() as conn:
            conn.execute('SELECT 1').fetchone()
        return {'status': 'ready'}
    except Exception as exc:
        raise HTTPException(503, 'Database unavailable') from exc


@app.post('/api/documents/uploads')
def create_upload(body: Upload, p: Principal = Depends(principal)):
    suffix = Path(body.filename).suffix.lower()
    if suffix not in {'.pdf', '.docx', '.txt', '.md', '.png', '.jpg', '.jpeg', '.webp'}:
        raise HTTPException(400, 'Allowed types: PDF, DOCX, TXT, MD, PNG, JPG, WEBP')
    doc_id = str(uuid.uuid4())
    project_id = (body.project_id or p.project_id or 'default').strip()
    key = f'tenants/{p.tenant}/incoming/{doc_id}/v1{suffix}'
    file_type = 'image' if suffix in {'.png', '.jpg', '.jpeg', '.webp'} else 'document'
    with connection() as conn:
        conn.execute('''INSERT INTO documents(id,tenant_id,project_id,file_type,title,owner_sub,allowed_groups,s3_key,status,current_version)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'pending',1)''',
                     (doc_id, p.tenant, project_id, file_type, body.filename, p.subject, ["workspace"], key))
        audit(conn, p.subject, p.tenant,
              'upload_requested', {'document_id': doc_id, 'project_id': project_id})
    upload_info = presign_upload(key, doc_id, 'application/octet-stream')
    return {'document_id': doc_id, 'project_id': project_id, **upload_info}


@app.put('/api/documents/local-upload/{document_id}')
async def local_upload(document_id: uuid.UUID, request: Request, p: Principal = Depends(principal)):
    """Automatic local disk fallback when S3_BUCKET is empty."""
    with connection() as conn:
        row = conn.execute(
            "SELECT s3_key FROM documents WHERE id=%s AND tenant_id=%s",
            (document_id, p.tenant),
        ).fetchone()
    if not row:
        raise HTTPException(404, 'Document not found')
    body = await request.body()
    if len(body) > settings().max_upload_bytes:
        raise HTTPException(413, 'Upload exceeds max_upload_bytes')
    save_object(row['s3_key'], body)
    return {'saved': True, 'document_id': str(document_id)}


class CompleteUpload(BaseModel):
    document_id: uuid.UUID


@app.post('/api/documents/complete')
def complete_upload(body: CompleteUpload, p: Principal = Depends(principal)):
    with connection() as conn:
        row = conn.execute("""SELECT s3_key,status FROM documents WHERE id=%s AND tenant_id=%s""",
                           (body.document_id, p.tenant)).fetchone()
    if not row:
        raise HTTPException(404, 'Document not found')
    if row['status'] == 'ready':
        return {'status': 'ready'}
    if row['status'] == 'processing':
        raise HTTPException(409, 'Already processing')
    try:
        process_s3_key(row['s3_key'])
    except Exception as exc:
        raise HTTPException(
            502, 'Ingestion failed. Check server logs and document status.') from exc
    return {'status': 'ready'}


@app.get('/api/documents')
def documents(project_id: str | None = None, p: Principal = Depends(principal)):
    proj = (project_id or p.project_id or 'default').strip()
    with connection() as conn:
        rows = conn.execute('''SELECT id,title,status,file_type,project_id,current_version,created_at,allowed_groups FROM documents
            WHERE tenant_id=%s AND (project_id=%s OR project_id='default') AND (allowed_groups && %s::text[] OR owner_sub=%s)
            ORDER BY created_at DESC LIMIT 100''', (p.tenant, proj, list(p.groups), p.subject)).fetchall()
    return {'documents': rows}


@app.get('/api/documents/{document_id}/artifacts')
async def document_artifacts(document_id: uuid.UUID, p: Principal = Depends(principal)):
    art = await get_document_artifact(str(document_id), p.tenant)
    if not art:
        raise HTTPException(404, 'Document artifacts not found')
    return art


@app.get('/api/graph')
async def knowledge_graph(
    project_id: str | None = None,
    document_id: str | None = None,
    p: Principal = Depends(principal),
):
    proj = (project_id or p.project_id or 'default').strip()
    graph_data = await get_project_visual_graph(p.tenant, proj, p.groups, p.subject, document_id=document_id)
    return {'project_id': proj, **graph_data}


@app.post('/api/chat')
async def ask(body: Ask, p: Principal = Depends(principal)):
    import anyio

    reason = classify_input(body.question)
    if reason:
        with connection() as conn:
            audit(conn, p.subject, p.tenant,
                  'guardrail_input_blocked', {'reason': reason})
        raise HTTPException(
            400, f'Input guardrail blocked this request ({reason}).')

    proj = (body.project_id or p.project_id or 'default').strip()
    effective_p = Principal(
        subject=p.subject,
        tenant=p.tenant,
        groups=p.groups,
        admin=p.admin,
        email=p.email,
        user_id=p.user_id,
        project_id=proj,
    )

    if settings().hitl_enabled and any(x in body.question.lower() for x in ('delete', 'export', 'send to', 'update policy')):
        with connection() as conn:
            row = conn.execute('INSERT INTO approvals(tenant_id,requester,question,status) VALUES (%s,%s,%s,%s) RETURNING id',
                               (p.tenant, p.subject, body.question, 'pending')).fetchone()
            audit(conn, p.subject, p.tenant,
                  'approval_requested', {'id': str(row['id'])})
        return {
            'answer': 'This request requires administrator approval before any action. Open the Approvals tab to review it.',
            'sources': [],
            'thinking': '',
            'graph_context': [],
            'status': 'pending_approval',
            'approval_id': str(row['id']),
        }

    conversation_id = body.conversation_id or uuid.uuid4()
    prior = history(p.tenant, conversation_id, project_id=proj)
    result = await anyio.to_thread.run_sync(
        lambda: chat(
            effective_p,
            body.question,
            prior,
            use_reasoning=body.use_reasoning,
            enable_web_search=body.enable_web_search,
        )
    )
    save_turn(p.tenant, conversation_id, body.question, result['answer'], project_id=proj, thinking=result.get('thinking', ''))
    await append_chat_message(p.tenant, proj, str(conversation_id), 'user', body.question)
    await append_chat_message(
        p.tenant, proj, str(conversation_id), 'assistant', result['answer'],
        thinking=result.get('thinking', ''), sources=result.get('sources', []),
    )
    if result.get('answer') == 'The response was blocked by the sensitive-data output guardrail.':
        with connection() as conn:
            audit(conn, p.subject, p.tenant, 'guardrail_output_blocked',
                  {'conversation_id': str(conversation_id)})
        result['status'] = 'guardrail_blocked'
        result['sources'] = []
    return {**result, 'conversation_id': str(conversation_id), 'project_id': proj}


@app.get('/api/agent/sessions')
async def get_agent_sessions(project_id: str | None = None, p: Principal = Depends(principal)):
    proj = (project_id or p.project_id or 'default').strip()
    sessions = await list_agent_sessions(p.tenant, project_id=proj)
    return {'sessions': sessions}


@app.post('/api/agent/sessions')
async def create_agent_session(body: AgentSessionCreate, p: Principal = Depends(principal)):
    proj = (body.project_id or p.project_id or 'default').strip()
    session_id = str(uuid.uuid4())
    pending_approval_id = None
    status_val = 'completed'

    if settings().hitl_enabled and any(x in body.goal.lower() for x in ('delete', 'export', 'send to', 'update policy', 'execute', 'modify')):
        with connection() as conn:
            row = conn.execute(
                'INSERT INTO approvals(tenant_id,requester,question,status) VALUES (%s,%s,%s,%s) RETURNING id',
                (p.tenant, p.subject, f'[Agent Session {session_id[:8]}] {body.goal}', 'pending'),
            ).fetchone()
            pending_approval_id = str(row['id'])
            audit(conn, p.subject, p.tenant, 'agent_approval_requested', {'session_id': session_id, 'approval_id': pending_approval_id})
        status_val = 'pending_approval'

    session_doc = await save_agent_session(
        session_id=session_id,
        tenant_id=p.tenant,
        project_id=proj,
        actor=p.subject,
        goal=body.goal,
        status=status_val,
        pending_approval_id=pending_approval_id,
        steps=[{'step': 'plan', 'detail': body.goal, 'status': status_val}],
    )
    return {'session': session_doc}


@app.get('/api/conversations/{conversation_id}/messages')
def conversation_messages(conversation_id: uuid.UUID, p: Principal = Depends(principal)):
    return {'conversation_id': str(conversation_id), 'messages': list_messages(p.tenant, conversation_id)}


@app.post('/api/feedback')
def feedback(body: Feedback, p: Principal = Depends(principal)):
    with connection() as conn:
        conn.execute('INSERT INTO feedback(tenant_id,actor,rating,note) VALUES (%s,%s,%s,%s)',
                     (p.tenant, p.subject, body.rating, body.note))
    return {'saved': True}


@app.get('/api/admin/metrics')
def metrics(p: Principal = Depends(principal)):
    with connection() as conn:
        docs = conn.execute(
            'SELECT status,count(*) AS total FROM documents WHERE tenant_id=%s GROUP BY status', (p.tenant,)).fetchall()
        fb = conn.execute(
            'SELECT rating,count(*) AS total FROM feedback WHERE tenant_id=%s GROUP BY rating', (p.tenant,)).fetchall()
    return {'documents': docs, 'feedback': fb}


class ApprovalDecision(BaseModel):
    approve: bool


@app.get('/api/approvals')
def list_approvals(p: Principal = Depends(principal)):
    if not p.admin:
        raise HTTPException(403, 'Admin only')
    with connection() as conn:
        rows = conn.execute(
            "SELECT id,requester,question,status,reviewer,created_at,reviewed_at FROM approvals WHERE tenant_id=%s ORDER BY created_at DESC LIMIT 100", (p.tenant,)).fetchall()
    return {'approvals': rows}


@app.post('/api/approvals/{approval_id}/decision')
def decide(approval_id: uuid.UUID, body: ApprovalDecision, p: Principal = Depends(principal)):
    if not p.admin:
        raise HTTPException(403, 'Admin only')
    with connection() as conn:
        row = conn.execute("UPDATE approvals SET status=%s,reviewer=%s,reviewed_at=now() WHERE id=%s AND tenant_id=%s AND status='pending' RETURNING id",
                           ('approved' if body.approve else 'rejected', p.subject, approval_id, p.tenant)).fetchone()
        if not row:
            raise HTTPException(404, 'Pending approval not found')
        audit(conn, p.subject, p.tenant, 'approval_decided', {
              'id': str(approval_id), 'approved': body.approve})
    # Approval is a decision record only; it never automatically executes a destructive action.
    return {'status': 'approved' if body.approve else 'rejected', 'executed': False}


@app.get('/api/admin/guardrails')
def guardrail_metrics(p: Principal = Depends(principal)):
    if not p.admin:
        raise HTTPException(403, 'Admin only')
    with connection() as conn:
        rows = conn.execute("""SELECT action,count(*) AS total FROM audit_events
            WHERE tenant_id=%s AND action IN ('guardrail_input_blocked','guardrail_output_blocked')
            GROUP BY action ORDER BY action""", (p.tenant,)).fetchall()
    return {'events': rows, 'mode': 'deterministic_demo', 'managed_bedrock_guardrails': False}
