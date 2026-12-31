"""Recherche dans PGVector : texte, filtrage par type, texte→image (CLIP), puis reclassement (cross-encoder)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from llama_index.core.vector_stores import (FilterOperator, MetadataFilter, MetadataFilters,
                                            VectorStoreQuery)

from . import models
from .config import settings
from .injection import neutralize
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


def _local_image(path: str | None) -> str | None:
    """Le chemin enregistré est celui de la machine qui a indexé (ex. Windows) : dans Docker, on retrouve l'image
    par ses deux derniers éléments, <document>/<image>."""
    if not path or Path(path).exists():
        return path
    local = settings.image_dir.joinpath(*re.split(r"[\\/]", path)[-2:])
    return str(local) if local.exists() else path


def _to_hits(res) -> list[Hit]:
    hits = []
    for node, score in zip(res.nodes or [], res.similarities or []):
        m = node.metadata or {}
        hits.append(Hit(text=node.get_content(), score=float(score), source=m.get("source", "?"),
                        page=m.get("page"), type=m.get("type", "text"),
                        image_path=_local_image(m.get("image_path")), meta=m))
    return hits


def rerank(query: str, hits: list[Hit], k: int) -> list[Hit]:
    """Reclasse les candidats ; le score vectoriel reste dans `hit.score`."""
    if not hits:
        return []
    scores = models.reranker().predict([(query, h.text) for h in hits], show_progress_bar=False)
    return [h for _, h in sorted(zip(scores, hits), key=lambda x: -x[0])][:k]


def search_text(query: str, k: int | None = None, types: list[str] | None = None,
                use_reranker: bool = True) -> list[Hit]:
    """Recherche sémantique dans les passages (texte / tableaux / descriptions d'images)."""
    k = k or settings.top_k
    if use_reranker and settings.reranker_model:
        return rerank(query, search_text(query, max(k, settings.rerank_candidates), types, use_reranker=False), k)
    q_emb = models.text_embedder().get_query_embedding(query)
    filters = None
    if types:
        filters = MetadataFilters(filters=[MetadataFilter(key="type", value=types, operator=FilterOperator.IN)])
    res = text_store().query(VectorStoreQuery(query_embedding=q_emb,
                                              similarity_top_k=k, filters=filters))
    return _to_hits(res)


def search_images(query: str, k: int = 3) -> list[Hit]:
    """Recherche texte→image dans l'espace CLIP.

    CLIP comprend mal le français : avec un reranker, on ajoute les images dont la DESCRIPTION correspond
    et on classe le tout sur la description."""
    if settings.reranker_model:
        hits = search_text(query, 10, ["image"], use_reranker=False) + _search_clip(query, 5)
        return rerank(query, list({h.image_path: h for h in reversed(hits)}.values()), k)
    return _search_clip(query, k)


def _search_clip(query: str, k: int) -> list[Hit]:
    res = image_store().query(VectorStoreQuery(query_embedding=models.clip_embed_text(query),
                                               similarity_top_k=k))
    return _to_hits(res)


def search_by_image(image_path: str, k: int = 3) -> list[Hit]:
    """Recherche image→image (ex. photo d'un panneau envoyée par le technicien)."""
    res = image_store().query(VectorStoreQuery(query_embedding=models.clip_embed_image(image_path),
                                               similarity_top_k=k))
    return _to_hits(res)


def format_context(hits: list[Hit], max_chars: int = 1800) -> str:
    return "\n\n".join(f"Source {i} {h.ref()} (score={h.score:.2f}):\n{neutralize(h.text[:max_chars])}"
                       for i, h in enumerate(hits, 1))
