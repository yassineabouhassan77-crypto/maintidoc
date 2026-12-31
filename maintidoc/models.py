"""Chargement paresseux (et mis en cache) des modèles : embeddings texte, CLIP, LLM, VLM."""
from __future__ import annotations

import base64
import logging
from functools import lru_cache
from pathlib import Path

import requests

from .config import settings

log = logging.getLogger(__name__)

# Un petit modèle peut répéter les mêmes phrases en boucle : pénalité calculée sur les 256 derniers
# tokens (64 par défaut, trop court pour une phrase entière) et longueur de réponse bornée.
# Rester à 1.05 : à 1.15, les réponses de qwen3-vl:2b s'allongeaient et bouclaient encore.
GEN_OPTIONS = {"repeat_penalty": 1.05, "repeat_last_n": 256, "num_predict": 700}


@lru_cache(maxsize=1)
def text_embedder():
    """Embeddings texte open source (BGE-M3 par défaut) via LlamaIndex."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    name = settings.text_embed_model
    # les modèles E5 sont entraînés avec ces préfixes
    e5 = {"query_instruction": "query: ", "text_instruction": "passage: "} if "e5" in name.lower() else {}
    return HuggingFaceEmbedding(model_name=name, **e5)


@lru_cache(maxsize=1)
def clip_model():
    """Modèle CLIP (sentence-transformers) : même espace vectoriel pour images et texte."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.clip_model)


def clip_embed_image(path: str | Path) -> list[float]:
    from PIL import Image

    img = Image.open(path).convert("RGB")
    return clip_model().encode(img, normalize_embeddings=True).tolist()


def clip_embed_text(text: str) -> list[float]:
    return clip_model().encode(text, normalize_embeddings=True).tolist()


def ollama_generate(prompt: str, model: str | None = None, images: list[str] | None = None,
                    system: str | None = None, temperature: float = 0.1, timeout: int = 300,
                    unload: bool = False) -> str:
    """Appel brut à l'API Ollama /api/generate (utilisé pour le RAG simple et le captioning)."""
    payload = {
        "model": model or settings.llm_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, **GEN_OPTIONS},
    }
    if system:
        payload["system"] = system
    if unload:  # Ollama libère le modèle juste après cette réponse
        payload["keep_alive"] = 0
    if images:
        payload["images"] = images
    r = requests.post(f"{settings.ollama_url}/api/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json().get("response", "").strip()


CAPTION_PROMPT = (
    "Décris précisément cette image extraite d'un document technique. "
    "Indique le type (schéma, figure, graphique, photo, tableau, équation), les éléments visibles, "
    "les libellés/textes lisibles, les flèches et relations, et ce que l'image explique. "
    "Réponds en français, en 4 à 8 phrases factuelles, sans inventer."
)


def caption_image(path: str | Path, context: str = "", unload: bool = False) -> str:
    """Génère une description textuelle d'une image via un VLM Ollama (Qwen2.5-VL / LLaVA).

    Repli : si aucun VLM n'est disponible, on renvoie une description minimale basée sur le
    contexte textuel de la page, pour que l'image reste interrogeable.
    """
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    prompt = CAPTION_PROMPT
    if context:
        prompt += f"\n\nTexte de la page autour de l'image (pour contexte) :\n{context[:1500]}"
    try:
        return ollama_generate(prompt, model=settings.vlm_model, images=[b64], timeout=600, unload=unload)
    except Exception as exc:  # VLM absent ou erreur réseau
        log.warning("Captioning VLM indisponible (%s) — description de repli utilisée.", exc)
        return f"Image extraite du document. Contexte de la page : {context[:600]}"
