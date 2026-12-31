"""Configuration centralisée (lue depuis les variables d'environnement / .env)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # PostgreSQL / PGVector
    pg_host: str = os.getenv("PG_HOST", "localhost")
    pg_port: int = int(os.getenv("PG_PORT", "5432"))
    pg_user: str = os.getenv("PG_USER", "maintidoc")
    pg_password: str = os.getenv("PG_PASSWORD", "maintidoc")
    pg_database: str = os.getenv("PG_DATABASE", "maintidoc")
    text_table: str = os.getenv("PG_TEXT_TABLE", "text_chunks")
    image_table: str = os.getenv("PG_IMAGE_TABLE", "image_chunks")

    # Modèles open source
    text_embed_model: str = os.getenv("TEXT_EMBED_MODEL", "BAAI/bge-m3")
    text_embed_dim: int = int(os.getenv("TEXT_EMBED_DIM", "1024"))
    clip_model: str = os.getenv("CLIP_MODEL", "clip-ViT-B-32")
    clip_dim: int = int(os.getenv("CLIP_DIM", "512"))

    # Reranker (cross-encoder) : nom Hugging Face ou dossier local ; vide = recherche vectorielle seule
    reranker_model: str = os.getenv("RERANKER_MODEL", "")
    rerank_candidates: int = int(os.getenv("RERANK_CANDIDATES", "30"))

    # Ollama
    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model: str = os.getenv("LLM_MODEL", "qwen2.5:7b")
    vlm_model: str = os.getenv("VLM_MODEL", "qwen2.5vl:7b")

    # Découpage / recherche
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "64"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    min_image_px: int = int(os.getenv("MIN_IMAGE_PX", "80"))

    # Signature des jetons d'approbation (création de tickets) ; pas de valeur par défaut
    approval_secret: str = field(default=os.getenv("APPROVAL_SECRET", ""), repr=False)

    # Dossiers
    data_dir: Path = ROOT / "data"
    image_dir: Path = ROOT / "data" / "images"


settings = Settings()
settings.image_dir.mkdir(parents=True, exist_ok=True)
