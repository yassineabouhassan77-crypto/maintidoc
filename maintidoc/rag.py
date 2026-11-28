"""Pipeline RAG simple (non agentique) : récupération → prompt → Qwen (Ollama)."""
from __future__ import annotations

from . import models
from .retrieval import Hit, format_context, search_images, search_text

SYSTEM_PROMPT = """Tu es MaintiDoc, un assistant documentaire pour techniciens de maintenance.
Règles :
- Réponds UNIQUEMENT à partir du CONTEXTE fourni. Si l'information n'y est pas, dis-le clairement.
- Cite tes sources après chaque affirmation au format [document, p.N].
- Sois précis, structuré et concis. Réponds dans la langue de la question.
- Tu ne pilotes aucun équipement et ne remplaces pas un technicien habilité."""


def answer(question: str, k: int = 5) -> dict:
    hits: list[Hit] = search_text(question, k=k)
    img_hits = search_images(question, k=2)
    # on ajoute les descriptions des images pertinentes (déduplication par chemin)
    known = {h.image_path for h in hits if h.image_path}
    hits += [h for h in img_hits if h.image_path not in known]

    prompt = f"CONTEXTE :\n{format_context(hits)}\n\nQUESTION : {question}\n\nRÉPONSE (avec citations) :"
    text = models.ollama_generate(prompt, system=SYSTEM_PROMPT)
    return {"answer": text, "sources": hits}
