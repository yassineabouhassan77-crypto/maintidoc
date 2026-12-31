"""Chargement paresseux (et mis en cache) des modèles : embeddings texte, CLIP, LLM, VLM."""
from __future__ import annotations

import base64
import logging
import re
from functools import lru_cache
from pathlib import Path

import requests

from .config import ROOT, settings

log = logging.getLogger(__name__)

# Un petit modèle peut répéter les mêmes phrases en boucle : pénalité calculée sur les 256 derniers
# tokens (64 par défaut, trop court pour une phrase entière) et longueur de réponse bornée.
# Rester à 1.05 : à 1.15, les réponses de qwen3-vl:2b s'allongeaient et bouclaient encore.
# num_ctx : même valeur pour tous les appels, sinon Ollama recharge le modèle à chaque changement.
NUM_CTX = 8192
GEN_OPTIONS = {"repeat_penalty": 1.05, "repeat_last_n": 256, "num_predict": 700, "num_ctx": NUM_CTX}


@lru_cache(maxsize=1)
def text_embedder():
    """Embeddings texte open source (BGE-M3 par défaut) via LlamaIndex."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    name = settings.text_embed_model
    # les modèles E5 sont entraînés avec ces préfixes
    e5 = {"query_instruction": "query: ", "text_instruction": "passage: "} if "e5" in name.lower() else {}
    return HuggingFaceEmbedding(model_name=name, **e5)


@lru_cache(maxsize=1)
def reranker():
    """Cross-encoder qui lit la question et le passage ensemble : plus lent mais plus précis que les vecteurs."""
    from sentence_transformers import CrossEncoder

    path = ROOT / settings.reranker_model  # un chemin relatif désigne un modèle du projet (models/...)
    return CrossEncoder(str(path) if path.is_dir() else settings.reranker_model, max_length=384)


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
                    unload: bool = False, schema: dict | None = None) -> str:
    """Appel brut à l'API Ollama /api/generate ; `schema` (JSON Schema) contraint la forme de la réponse."""
    payload = {
        "model": model or settings.llm_model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, **GEN_OPTIONS},
    }
    if system:
        payload["system"] = system
    if schema:
        payload["format"] = schema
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


def drop_repeats(text: str) -> str:
    """Retire les éléments déjà cités. Le VLM 2B boucle parfois dans une énumération (« le capteur de pression,
    le capteur de niveau, le capteur de pression… »), ce qui noie la description dans l'index."""
    seen, kept = set(), []
    for part in re.split(r"(?<=[,;.])(?=\s)", text):  # l'espace exigé protège « 01.12.2021 » et « 6,2 »
        key = re.sub(r"\W+", " ", part.lower()).strip()
        if key and key in seen:
            continue
        seen.add(key)
        kept.append(part)
    return re.sub(r"[,;\s]+$", ".", "".join(kept).strip())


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
        return drop_repeats(ollama_generate(prompt, model=settings.vlm_model, images=[b64], timeout=600,
                                            unload=unload))
    except Exception as exc:  # VLM absent ou erreur réseau
        log.warning("Captioning VLM indisponible (%s) — description de repli utilisée.", exc)
        return f"Image extraite du document. Contexte de la page : {context[:600]}"
