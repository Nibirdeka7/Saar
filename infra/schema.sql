CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
 email text UNIQUE NOT NULL,
 password_hash text NOT NULL,
 tenant_id text NOT NULL DEFAULT 'demo-workspace',
 role text NOT NULL DEFAULT 'member' CHECK(role IN ('admin','member')),
 created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS users_email_idx ON users(email);

CREATE TABLE IF NOT EXISTS documents (
 id uuid PRIMARY KEY, tenant_id text NOT NULL, title text NOT NULL, owner_sub text NOT NULL,
 allowed_groups text[] NOT NULL, s3_key text NOT NULL UNIQUE,
 status text NOT NULL CHECK(status IN ('pending','processing','ready','failed','retired')),
 current_version integer NOT NULL DEFAULT 1, created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE documents ADD COLUMN IF NOT EXISTS project_id text NOT NULL DEFAULT 'default';
ALTER TABLE documents ADD COLUMN IF NOT EXISTS file_type text NOT NULL DEFAULT 'document';

CREATE INDEX IF NOT EXISTS documents_acl_idx ON documents(tenant_id,status);
CREATE INDEX IF NOT EXISTS documents_project_idx ON documents(tenant_id,project_id,status);

CREATE TABLE IF NOT EXISTS feedback (
 id bigserial PRIMARY KEY, tenant_id text NOT NULL, actor text NOT NULL,
 rating integer NOT NULL CHECK(rating BETWEEN -1 AND 1), note text NOT NULL,
 created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE feedback ADD COLUMN IF NOT EXISTS project_id text NOT NULL DEFAULT 'default';

CREATE TABLE IF NOT EXISTS audit_events (
 id bigserial PRIMARY KEY, actor text NOT NULL, tenant_id text NOT NULL,
 action text NOT NULL, detail jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS project_id text NOT NULL DEFAULT 'default';

CREATE INDEX IF NOT EXISTS audit_tenant_time ON audit_events(tenant_id,created_at DESC);

CREATE TABLE IF NOT EXISTS approvals (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), tenant_id text NOT NULL,
 requester text NOT NULL, question text NOT NULL, status text NOT NULL DEFAULT 'pending',
 reviewer text, created_at timestamptz NOT NULL DEFAULT now(), reviewed_at timestamptz
);

ALTER TABLE approvals ADD COLUMN IF NOT EXISTS project_id text NOT NULL DEFAULT 'default';

CREATE INDEX IF NOT EXISTS approvals_tenant_idx ON approvals(tenant_id,status);

-- Persistent short-term conversation memory (Neon Postgres, no local database).
CREATE TABLE IF NOT EXISTS chat_messages (
 id bigserial PRIMARY KEY,
 tenant_id text NOT NULL,
 conversation_id uuid NOT NULL,
 role text NOT NULL CHECK(role IN ('user','assistant')),
 content text NOT NULL,
 created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS project_id text NOT NULL DEFAULT 'default';
ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS thinking text NOT NULL DEFAULT '';

CREATE INDEX IF NOT EXISTS chat_messages_session_idx ON chat_messages(tenant_id,conversation_id,id DESC);

CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL DEFAULT 'default',
    title TEXT NOT NULL,
    page_number INT NOT NULL DEFAULT 1,
    section TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE parent_chunks ADD COLUMN IF NOT EXISTS project_id TEXT NOT NULL DEFAULT 'default';

CREATE INDEX IF NOT EXISTS idx_parent_chunks_tenant ON parent_chunks (tenant_id);
CREATE INDEX IF NOT EXISTS idx_parent_chunks_project ON parent_chunks (tenant_id, project_id);
CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc ON parent_chunks (document_id);

-- pgvector Child Chunks replacing Pinecone
CREATE TABLE IF NOT EXISTS child_chunks (
    id TEXT PRIMARY KEY,
    parent_chunk_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT '',
    project_id TEXT NOT NULL DEFAULT 'default',
    acl_groups TEXT[] NOT NULL DEFAULT ARRAY['workspace'],
    chunk_type TEXT NOT NULL DEFAULT 'child' CHECK(chunk_type IN ('child', 'image_summary', 'pdf_table')),
    content TEXT NOT NULL,
    image_url TEXT NOT NULL DEFAULT '',
    embedding vector(1024),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE child_chunks ADD COLUMN IF NOT EXISTS id TEXT;
ALTER TABLE child_chunks ADD COLUMN IF NOT EXISTS parent_chunk_id TEXT;
ALTER TABLE child_chunks ADD COLUMN IF NOT EXISTS user_id TEXT NOT NULL DEFAULT '';
ALTER TABLE child_chunks ADD COLUMN IF NOT EXISTS acl_groups TEXT[] NOT NULL DEFAULT ARRAY['workspace'];
ALTER TABLE child_chunks ADD COLUMN IF NOT EXISTS chunk_type TEXT NOT NULL DEFAULT 'child';
ALTER TABLE child_chunks ADD COLUMN IF NOT EXISTS image_url TEXT NOT NULL DEFAULT '';
ALTER TABLE child_chunks ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

CREATE INDEX IF NOT EXISTS idx_child_chunks_tenant_proj_type ON child_chunks (tenant_id, project_id, chunk_type);
CREATE INDEX IF NOT EXISTS idx_child_chunks_doc ON child_chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_child_chunks_embedding ON child_chunks USING hnsw (embedding vector_cosine_ops);
