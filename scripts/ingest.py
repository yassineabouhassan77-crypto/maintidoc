"""CLI d'indexation : python scripts/ingest.py data/pdfs/attention_is_all_you_need.pdf [--no-caption] [--reset]"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maintidoc.ingestion import ingest_pdf  # noqa: E402
from maintidoc.store import reset_tables  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pdf", nargs="?", default="data/pdfs/attention_is_all_you_need.pdf")
    p.add_argument("--no-caption", action="store_true", help="ne pas appeler le VLM pour décrire les images")
    p.add_argument("--reset", action="store_true", help="vider les tables avant indexation")
    a = p.parse_args()
    if a.reset:
        reset_tables()
    print(json.dumps(ingest_pdf(a.pdf, caption=not a.no_caption), indent=2, ensure_ascii=False))
