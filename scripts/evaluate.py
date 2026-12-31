"""Évalue la recherche sur data/eval/questions.jsonl : nDCG@5, MRR@10 et réussite@5.

    python scripts/evaluate.py                                      # index actuel
    python scripts/evaluate.py --embedder BAAI/bge-small-en-v1.5    # autre modèle, mêmes passages, en mémoire
    python scripts/evaluate.py --reranker cross-encoder/mmarco-mMiniLMv2-L12-H384-v1

L'unité évaluée est la PAGE : plusieurs passages d'une même page comptent une seule fois, à leur meilleur rang.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from maintidoc.config import ROOT, settings  # noqa: E402

Page = tuple[str, int]


def unique_pages(pages: list[Page]) -> list[Page]:
    return list(dict.fromkeys(pages))


def ndcg(ranked: list[Page], gold: set[Page], k: int = 5) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(ranked[:k]) if p in gold)
    return dcg / sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))


def mrr(ranked: list[Page], gold: set[Page], k: int = 10) -> float:
    return next((1 / (i + 1) for i, p in enumerate(ranked[:k]) if p in gold), 0.0)


def load_chunks() -> list[tuple[Page, str]]:
    import psycopg2

    conn = psycopg2.connect(host=settings.pg_host, port=settings.pg_port, user=settings.pg_user,
                            password=settings.pg_password, dbname=settings.pg_database)
    with conn, conn.cursor() as cur:
        cur.execute(f"""SELECT metadata_->>'source', (metadata_->>'page')::int, text FROM "data_{settings.text_table}" """)
        rows = cur.fetchall()
    conn.close()
    return [((s, p), t) for s, p, t in rows]


def index_search(questions: list[str], k: int):
    from maintidoc.retrieval import search_text

    return [[((h.source, h.page), h.text) for h in search_text(q, k=k, use_reranker=False)]
            for q in questions]


def memory_search(questions: list[str], k: int, model_name: str):
    from sentence_transformers import SentenceTransformer

    chunks = load_chunks()
    model = SentenceTransformer(model_name)
    e5 = "e5" in model_name.lower()
    docs = model.encode([("passage: " if e5 else "") + t for _, t in chunks], normalize_embeddings=True)
    queries = model.encode([("query: " if e5 else "") + q for q in questions], normalize_embeddings=True)
    return [[chunks[i] for i in (-row).argsort()[:k]] for row in queries @ docs.T]


def rerank(questions: list[str], results, model_name: str):
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, max_length=384)
    out, times = [], []
    for q, hits in zip(questions, results):
        t0 = time.time()
        scores = model.predict([(q, t) for _, t in hits], show_progress_bar=False)
        times.append(time.time() - t0)
        out.append([h for _, h in sorted(zip(scores, hits), key=lambda x: -x[0])])
    print(f"reclassement : {sorted(times)[len(times) // 2] * 1000:.0f} ms par question (médiane, {model.device})")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--questions", default=str(ROOT / "data" / "eval" / "questions.jsonl"))
    p.add_argument("--embedder", help="modèle d'embeddings à tester en mémoire (défaut : index PGVector actuel)")
    p.add_argument("--reranker", help="cross-encoder qui reclasse les candidats")
    p.add_argument("--candidates", type=int, default=20)
    p.add_argument("--output", help="fichier JSON des résultats détaillés")
    p.add_argument("--show-misses", action="store_true", help="afficher les questions sans bonne page dans le top 5")
    a = p.parse_args()

    qs = [json.loads(line) for line in Path(a.questions).read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [q["question"] for q in qs]
    t0 = time.time()
    results = memory_search(texts, a.candidates, a.embedder) if a.embedder else index_search(texts, a.candidates)
    t_search = time.time() - t0
    if a.reranker:
        results = rerank(texts, results, a.reranker)

    rows, groups = [], defaultdict(list)
    for q, hits in zip(qs, results):
        gold = {(q["source"], page) for page in q["pages"]}
        ranked = unique_pages([page for page, _ in hits])
        row = {"id": q["id"], "ndcg@5": ndcg(ranked, gold), "mrr@10": mrr(ranked, gold),
               "hit@5": float(bool(gold & set(ranked[:5]))), "candidat": float(bool(gold & set(ranked))),
               "top5": [f"{s} p.{n}" for s, n in ranked[:5]]}
        rows.append(row)
        groups["toutes"].append(row)
        groups[q["source"].removesuffix(".pdf")].append(row)

    name = (a.embedder or f"{settings.text_embed_model} (index)") + (f" + {a.reranker}" if a.reranker else "")
    print(f"\n{name} — recherche {t_search:.1f} s")
    print(f"{'':38s}{'n':>4s}{'nDCG@5':>9s}{'MRR@10':>9s}{'hit@5':>8s}{'top ' + str(a.candidates):>8s}")
    for g, r in groups.items():
        mean = {m: sum(x[m] for x in r) / len(r) for m in ("ndcg@5", "mrr@10", "hit@5", "candidat")}
        print(f"{g:38s}{len(r):4d}{mean['ndcg@5']:9.3f}{mean['mrr@10']:9.3f}{mean['hit@5']:8.0%}{mean['candidat']:8.0%}")
    if a.show_misses:
        for q, r in zip(qs, rows):
            if not r["hit@5"]:
                print(f"- {r['id']} {q['question']} attendu p.{q['pages']} → {r['top5'][:3]}")
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps({"systeme": name, "questions": rows}, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
