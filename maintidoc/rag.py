"""Pipeline RAG simple (non agentique) : récupération → prompt → Qwen (Ollama)."""
from __future__ import annotations

from . import answers, models
from .retrieval import Hit, format_context, search_by_image, search_images, search_text

SYSTEM_PROMPT = """Tu es MaintiDoc, un assistant documentaire pour techniciens de maintenance.
Règles :
- Réponds UNIQUEMENT à partir du CONTEXTE fourni. Si l'information n'y est pas, dis-le clairement.
- Cite tes sources après chaque affirmation au format [document, p.N].
- Sois précis, structuré et concis. Réponds dans la langue de la question.
- Réponds en 5 phrases maximum, sans répéter une information déjà donnée.
- Tu ne pilotes aucun équipement et ne remplaces pas un technicien habilité."""


def answer(question: str, k: int = 5, image_path: str | None = None) -> dict:
    # photo jointe : les figures du document qui lui ressemblent le plus passent en premier
    hits: list[Hit] = search_by_image(image_path, k=2) if image_path else []
    note = (f"\n\nL'utilisateur a joint une photo. Les sources 1 à {len(hits)} sont les figures du document "
            "qui lui ressemblent le plus." if hits else "")
    # puis le texte et les descriptions des images pertinentes (déduplication par chemin)
    for h in search_text(question, k=k) + search_images(question, k=2):
        if not h.image_path or h.image_path not in {x.image_path for x in hits}:
            hits.append(h)

    return respond(question, hits, note)


def respond(question: str, hits: list[Hit], note: str = "") -> dict:
    """Réponse structurée ; repli sur du texte libre si le modèle n'arrive pas à suivre le format."""
    points = answers.generate(question, hits, note)
    if points is not None:
        return {"answer": answers.render(points), "points": points, "sources": hits}
    prompt = f"CONTEXTE :\n{format_context(hits)}{note}\n\nQUESTION : {question}\n\nRÉPONSE (avec citations) :"
    text = models.ollama_generate(prompt, system=SYSTEM_PROMPT)
    return {"answer": text, "points": [], "sources": hits}
