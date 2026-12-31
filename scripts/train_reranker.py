"""Fine-tuning du reranker (cross-encoder) sur data/eval/rerank_train.jsonl.

    python scripts/train_reranker.py                   # écrit models/reranker-maintidoc

Perte listwise : pour chaque question, le bon passage doit obtenir le meilleur score face à des négatifs difficiles
tirés au sort à chaque époque. La validation classe tous les candidats, comme dans l'application.
Ne dépend que de torch et transformers : peut tourner dans un autre environnement qui a CUDA.
15 % des pages servent de validation ; on garde l'époque qui y a le meilleur MRR. Le jeu de test n'est jamais lu.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")


def score(model, tok, group: dict, max_length: int, sample: int | None = None) -> torch.Tensor:
    neg = group["negatives"]
    docs = [group["positive"], *(random.sample(neg, sample) if sample and sample < len(neg) else neg)]
    enc = tok([group["question"]] * len(docs), docs, truncation="only_second", max_length=max_length,
              padding=True, return_tensors="pt").to(model.device)
    return model(**enc).logits.squeeze(-1)


@torch.inference_mode()
def dev_mrr(model, tok, groups: list[dict], max_length: int) -> float:
    model.eval()
    total = 0.0
    for g in groups:
        s = score(model, tok, g, max_length)
        total += 1 / (1 + int((s[1:] >= s[0]).sum()))
    return total / len(groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    p.add_argument("--data", default=str(ROOT / "data" / "eval" / "rerank_train.jsonl"))
    p.add_argument("--output", default=str(ROOT / "models" / "reranker-maintidoc"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--accumulate", type=int, default=8, help="questions par mise à jour")
    p.add_argument("--negatives", type=int, default=7, help="négatifs par question et par époque")
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    groups = [json.loads(x) for x in Path(a.data).read_text(encoding="utf-8").splitlines()]
    pages = sorted({(g["source"], g["page"]) for g in groups})
    dev_pages = set(random.sample(pages, max(1, round(len(pages) * 0.15))))
    dev = [g for g in groups if (g["source"], g["page"]) in dev_pages]
    train = [g for g in groups if (g["source"], g["page"]) not in dev_pages]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base).to(device)
    steps = a.epochs * len(train) // a.accumulate
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)

    best = dev_mrr(model, tok, dev, a.max_length)
    print(f"{device} | {len(train)} questions d'entraînement, {len(dev)} de validation | MRR initial {best:.3f}", flush=True)
    saved = False
    for epoch in range(1, a.epochs + 1):
        model.train()
        random.shuffle(train)
        t0, total = time.time(), 0.0
        for i, g in enumerate(train, start=1):
            s = score(model, tok, g, a.max_length, a.negatives)
            loss = torch.nn.functional.cross_entropy(s.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device))
            (loss / a.accumulate).backward()
            total += loss.item()
            if i % a.accumulate == 0 or i == len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        mrr = dev_mrr(model, tok, dev, a.max_length)
        print(f"époque {epoch} : perte {total / len(train):.3f}, MRR validation {mrr:.3f}, {time.time() - t0:.0f} s", flush=True)
        if mrr > best:
            best, saved = mrr, True
            model.save_pretrained(a.output)
            tok.save_pretrained(a.output)
    print(f"meilleur MRR validation {best:.3f} ; " + (f"modèle enregistré dans {a.output}" if saved else
                                                     "aucune amélioration, rien n'a été enregistré"))
