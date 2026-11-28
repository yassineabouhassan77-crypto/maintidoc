"""Recherche dans PGVector : texte (BGE-M3), filtrage par type, et texte→image (CLIP)."""
from __future__ import annotations

from dataclasses import dataclass, field

from llama_index.core.vector_stores import (FilterOperator, MetadataFilter, MetadataFilters,
                                            VectorStoreQuery)

from . import models
from .config import settings
from .store import image_store, text_store


@dataclass
class Hit:
    text: str
    score: float
    source: str
    page: int | None
    type: str
    image_path: str | None = None
    meta: dict = field(default_factory=dict)

    def ref(self) -> str:
        return f"[{self.source}, p.{self.page}, {self.type}]"


def _to_hits(res) -> list[Hit]:
    hits = []
    for node, score in zip(res.nodes or [], res.similarities or []):
        m = node.metadata or {}
        hits.append(Hit(text=node.get_content(), score=float(score), source=m.get("source", "?"),
                        page=m.get("page"), type=m.get("type", "text"),
                        image_path=m.get("image_path"), meta=m))
    return hits


def search_text(query: str, k: int | None = None, types: list[str] | None = None) -> list[Hit]:
    """Recherche sémantique dans les passages (texte / tableaux / descriptions d'images)."""
    q_emb = models.text_embedder().get_query_embedding(query)
    filters = None
    if types:
        filters = MetadataFilters(filters=[MetadataFilter(key="type", value=types, operator=FilterOperator.IN)])
    res = text_store().query(VectorStoreQuery(query_embedding=q_emb,
                                              similarity_top_k=k or settings.top_k, filters=filters))
    return _to_hits(res)


def search_images(query: str, k: int = 3) -> list[Hit]:
    """Recherche texte→image dans l'espace CLIP."""
    res = image_store().query(VectorStoreQuery(query_embedding=models.clip_embed_text(query),
                                               similarity_top_k=k))
    return _to_hits(res)


def search_by_image(image_path: str, k: int = 3) -> list[Hit]:
    """Recherche image→image (ex. photo d'un panneau envoyée par le technicien)."""
    res = image_store().query(VectorStoreQuery(query_embedding=models.clip_embed_image(image_path),
                                               similarity_top_k=k))
    return _to_hits(res)


def format_context(hits: list[Hit], max_chars: int = 1200) -> str:
    return "\n\n".join(f"Source {i} {h.ref()} (score={h.score:.2f}):\n{h.text[:max_chars]}"
                       for i, h in enumerate(hits, 1))
