from functools import lru_cache
from pydantic import AliasChoices, Field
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

    # AWS Bedrock 4-Tier Models
    bedrock_decision_model: str = Field(
        default='amazon.nova-lite-v1:0',
        validation_alias=AliasChoices('BEDROCK_DECISION_MODEL', 'DECISION_MODEL'),
    )
    bedrock_cheap_model: str = Field(
        default='us.anthropic.claude-haiku-4-5-20251001-v1:0',
        validation_alias=AliasChoices('BEDROCK_CHEAP_MODEL', 'CHEAP_MODEL'),
    )
    bedrock_complex_model: str = Field(
        default='us.anthropic.claude-sonnet-4-6',
        validation_alias=AliasChoices('BEDROCK_COMPLEX_MODEL', 'COMPLEX_MODEL'),
    )
    bedrock_reasoning_model: str = Field(
        default='us.anthropic.claude-sonnet-4-6',
        validation_alias=AliasChoices('BEDROCK_REASONING_MODEL', 'REASONING_MODEL'),
    )
    bedrock_vision_model: str = Field(
        default='us.anthropic.claude-sonnet-4-6',
        validation_alias=AliasChoices('BEDROCK_VISION_MODEL', 'VISION_MODEL'),
    )
    bedrock_embed_model: str = 'amazon.titan-embed-text-v2:0'
    bedrock_chat_model: str = 'amazon.nova-lite-v1:0'
    bedrock_rerank_model: str = 'cohere.rerank-v3-5:0'
    reasoning_budget_tokens: int = 2048
    embed_dim: int = 1024

    # Backward-compatible attribute properties
    @property
    def decision_model(self) -> str:
        return self.bedrock_decision_model

    @property
    def cheap_model(self) -> str:
        return self.bedrock_cheap_model

    @property
    def complex_model(self) -> str:
        return self.bedrock_complex_model

    @property
    def vision_model(self) -> str:
        return self.bedrock_vision_model

    @property
    def reasoning_model(self) -> str:
        return self.bedrock_reasoning_model

    # Databases: Neon Postgres (pgvector + Procrastinate), MongoDB Atlas, Neo4j AuraDB
    database_url: str = ''
    mongodb_uri: str = ''
    mongodb_db_name: str = Field(
        default='saar_v3',
        validation_alias=AliasChoices('MONGODB_DB_NAME', 'MONGODB_DB'),
    )
    neo4j_uri: str = ''
    neo4j_username: str = Field(
        default='neo4j',
        validation_alias=AliasChoices('NEO4J_USERNAME', 'NEO4J_USER'),
    )
    neo4j_password: str = ''

    @property
    def mongodb_db(self) -> str:
        return self.mongodb_db_name

    @property
    def neo4j_user(self) -> str:
        return self.neo4j_username

    # Pinecone (Optional backward compatibility)
    pinecone_api_key: str = ''
    pinecone_index_name: str = 'prod-rag-ai-index'
    pinecone_cloud: str = 'aws'
    pinecone_region: str = 'us-east-1'
    pinecone_ready_timeout: int = 180

    # External Agents / Web Search / Tracing
    exa_api_key: str = ''
    tavily_api_key: str = ''
    sai_api_key: str = Field(
        default='',
        validation_alias=AliasChoices('SAI_API_KEY', 'SIMULA_API_KEY'),
    )
    sai_api_url: str = Field(
        default='https://api.simular.ai',
        validation_alias=AliasChoices('SAI_API_URL', 'SIMULA_API_URL'),
    )
    langchain_tracing_v2: str = 'false'
    langchain_api_key: str = ''

    @property
    def simula_api_key(self) -> str:
        return self.sai_api_key

    @property
    def simula_api_url(self) -> str:
        return self.sai_api_url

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
