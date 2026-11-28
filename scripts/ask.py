"""CLI de question : python scripts/ask.py "Quel score BLEU obtient le Transformer big ?" [--simple]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--simple", action="store_true", help="RAG simple au lieu de l'agent")
    p.add_argument("--image", help="chemin d'une photo à joindre")
    a = p.parse_args()

    if a.simple:
        from maintidoc.rag import answer
        res = answer(a.question)
    else:
        from maintidoc.agent import build_agent, run
        res = run(build_agent(verbose=True), a.question, image_path=a.image)
        print("Outils :", " -> ".join(s["tool"] for s in res["steps"]))
    print("\n" + res["answer"] + "\n\nSources :")
    for h in res["sources"]:
        print(" ", h.ref(), f"{h.score:.2f}")
