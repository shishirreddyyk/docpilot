from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration is read from environment variables / a .env file."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Which provider to use: "openai", "azure", "ollama", or "gemini"
    provider: str = "openai"

    # --- OpenAI ---
    openai_api_key: str = ""
    chat_model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-small"

    # --- Azure OpenAI (used only when provider == "azure") ---
    azure_openai_api_key: str = ""
    azure_openai_endpoint: str = ""
    openai_api_version: str = "2024-10-21"
    azure_chat_deployment: str = ""
    azure_embed_deployment: str = ""

    # --- Ollama (fully local, free; used only when provider == "ollama") ---
    ollama_chat_model: str = "llama3.2"
    ollama_embed_model: str = "nomic-embed-text"

    # --- Google Gemini (free tier; used only when provider == "gemini") ---
    google_api_key: str = ""
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_embed_model: str = "models/embedding-001"

    # --- Vector store ---
    chroma_dir: str = "./chroma_db"
    collection: str = "docpilot"

    # --- RAG parameters ---
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4

    data_dir: str = "./data"


settings = Settings()
