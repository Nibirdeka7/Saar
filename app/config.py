from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    # AWS Core & Storage
    aws_region: str = 'ap-southeast-2'
    aws_access_key_id: str = ''
    aws_secret_access_key: str = ''
    s3_bucket: str = ''
    local_upload_dir: str = 'data/uploads'
    max_upload_bytes: int = 10485760

    # AWS Bedrock Models (v3 Tiered Routing)
    bedrock_embed_model: str = 'amazon.titan-embed-text-v2:0'
    bedrock_chat_model: str = 'amazon.nova-lite-v1:0'
    decision_model: str = 'amazon.nova-lite-v1:0'
    cheap_model: str = 'us.anthropic.claude-haiku-4-5-20251001-v1:0'
    complex_model: str = 'us.anthropic.claude-sonnet-4-6'
    vision_model: str = 'us.anthropic.claude-sonnet-4-6'
    reasoning_model: str = 'us.anthropic.claude-sonnet-4-6'
    reasoning_budget_tokens: int = 2048
    bedrock_rerank_model: str = 'cohere.rerank-v3-5:0'
    embed_dim: int = 1024

    # Databases: Neon Postgres (pgvector + Procrastinate), MongoDB Atlas, Neo4j AuraDB
    database_url: str = ''
    mongodb_uri: str = ''
    mongodb_db: str = 'saar_v3'
    neo4j_uri: str = ''
    neo4j_user: str = 'neo4j'
    neo4j_password: str = ''

    # Pinecone (Optional / Dual Dense Vector Support)
    pinecone_api_key: str = ''
    pinecone_index_name: str = 'prod-rag-ai-index'
    pinecone_cloud: str = 'aws'
    pinecone_region: str = 'us-east-1'
    pinecone_ready_timeout: int = 180

    # Free Web Search (Advanced Reflection)
    exa_api_key: str = ''
    tavily_api_key: str = ''

    # RAG v2/v3 Retrieval & Context Budgeting
    parent_chunk_size: int = 1800
    parent_chunk_overlap: int = 200
    child_chunk_size: int = 400
    child_chunk_overlap: int = 60
    vector_top_k: int = 20
    bm25_top_k: int = 20
    hybrid_top_k: int = 15
    rerank_top_n: int = 5
    min_relevance: float = 0.25
    max_context_chars: int = 7500

    # Governance, Memory & Auth
    hitl_enabled: bool = True
    memory_turns: int = 6
    auth_secret_key: str = 'production-rag-auth-secret-key-atlas-enterprise-rag-2026'
    auth_token_expire_hours: int = 24
    cors_origins: str = 'http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000,http://127.0.0.1:8000'


@lru_cache
def settings() -> Settings:
    return Settings()
