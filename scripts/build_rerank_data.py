"""Construit les données d'entraînement du reranker à partir des manuels indexés.

Un LLM local écrit des questions de technicien pour chaque passage ; les négatifs difficiles sont les passages
que la recherche actuelle remonte à tort. Les pages du jeu de test (data/eval/questions.jsonl) sont exclues
partout, comme positifs et comme négatifs.

    python scripts/build_rerank_data.py --llm qwen3.5:4b      # reprise automatique si interrompu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from evaluate import load_chunks  # noqa: E402

from maintidoc.config import ROOT, settings  # noqa: E402
from maintidoc.retrieval import search_text  # noqa: E402

PROMPT = """Voici un extrait d'un manuel de maintenance. Écris 2 questions en français qu'un technicien poserait
sur le terrain et dont la réponse est dans l'extrait.
- Parle comme un technicien : décris le besoin ou le symptôme, sans recopier les phrases de l'extrait.
- Chaque question porte sur une information précise (valeur, cause, étape, périodicité, pièce).
- La question doit se comprendre seule : ne dis jamais « l'extrait », « le texte », « la figure » ou « le manuel ».

Extrait :
{text}"""
SCHEMA = {"type": "object", "required": ["questions"], "properties": {
    "questions": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2}}}
BANNED = re.compile(r"extrait|\btexte\b|\bfigure\b|\bmanuel\b|\bdocument\b|\bimage\b|\btableau\b", re.IGNORECASE)


def ask(text: str, llm: str, unload: bool = False) -> list[str]:
    r = requests.post(f"{settings.ollama_url}/api/chat", timeout=180, json={
        "model": llm, "stream": False, "think": False, "format": SCHEMA,
        "messages": [{"role": "user", "content": PROMPT.format(text=text[:2500])}],
        "options": {"temperature": 0.4, "seed": 1, "num_predict": 250},
        **({"keep_alive": 0} if unload else {})})  # sinon la mémoire d'Ollama grossit à chaque appel
    r.raise_for_status()
    try:
        questions = json.loads(r.json()["message"]["content"])["questions"]
    except (ValueError, KeyError):
        return []
    return [q.strip() for q in questions if 15 < len(q) < 220 and "?" in q and not BANNED.search(q)]


def mine(question: str, page: tuple[str, int], test_pages: set, n: int) -> list[str]:
    """Passages que la recherche remonte à tort. Même page ou page voisine : la réponse peut s'y trouver aussi,
    ce n'est pas un vrai négatif."""
    return [h.text for h in search_text(question, k=n + 20, use_reranker=False)
            if (h.source, h.page) not in test_pages
            and not (h.source == page[0] and abs((h.page or 0) - page[1]) <= 1)][:n]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--llm", default=settings.llm_model)
    p.add_argument("--output", default=str(ROOT / "data" / "eval" / "rerank_train.jsonl"))
    p.add_argument("--negatives", type=int, default=19)
    p.add_argument("--limit", type=int, help="nombre maximal de passages (essai)")
    p.add_argument("--exclude", nargs="*", default=["attention_is_all_you_need.pdf"], help="PDF hors domaine")
    p.add_argument("--remine", action="store_true", help="recalculer seulement les négatifs, sans LLM")
    a = p.parse_args()

    test = [json.loads(x) for x in (ROOT / "data/eval/questions.jsonl").read_text(encoding="utf-8").splitlines() if x]
    test_pages = {(q["source"], n) for q in test for n in q["pages"]}
    out = Path(a.output)
    done = {json.loads(x)["chunk"] for x in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()

    if a.remine:
        rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
        for r in rows:
            r["negatives"] = mine(r["question"], (r["source"], r["page"]), test_pages, a.negatives)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{len(rows)} questions, {min(len(r['negatives']) for r in rows)} négatifs au minimum")
        sys.exit()

    chunks = [(page, text) for page, text in load_chunks()
              if page not in test_pages and page[0] not in a.exclude and len(text) > 250]
    todo = [(hashlib.md5(t.encode()).hexdigest()[:12], pg, t) for pg, t in chunks]
    todo = sorted(x for x in todo if x[0] not in done)[:a.limit]
    print(f"{len(chunks)} passages utilisables, {len(todo)} à traiter", flush=True)

    t0, kept = time.time(), 0
    with out.open("a", encoding="utf-8") as f:
        for n, (key, page, text) in enumerate(todo, start=1):
            for q in ask(text, a.llm, unload=n % 25 == 0):
                if neg := mine(q, page, test_pages, a.negatives):
                    f.write(json.dumps({"chunk": key, "source": page[0], "page": page[1], "question": q,
                                        "positive": text, "negatives": neg}, ensure_ascii=False) + "\n")
                    kept += 1
            f.flush()
            if n % 20 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} passages, {kept} questions, {time.time() - t0:.0f} s", flush=True)
