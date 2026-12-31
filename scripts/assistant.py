"""Assistant LangGraph en ligne de commande (le serveur MCP doit tourner).

python scripts/assistant.py "Quelles pannes a eues CMP-01 ?"
python scripts/assistant.py "Ouvre un ticket pour CMP-03 : fuite d'huile" --user "S. Moreau"
"""
import argparse
import asyncio
import getpass
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langgraph.types import Command  # noqa: E402

from maintidoc import auth  # noqa: E402
from maintidoc.graph import MCP_URL, build_graph, load_tools  # noqa: E402


async def main(question: str, user: str, image: str) -> None:
    try:
        tools = await load_tools()
    except Exception:  # noqa: BLE001
        sys.exit(f"Serveur MCP injoignable ({MCP_URL}). Lancer : python -m maintidoc.mcp_server")
    graph = build_graph(tools)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    state = await graph.ainvoke({"question": question, "image_path": image}, config)

    if pending := state.get("__interrupt__"):
        t, existing = pending[0].value["ticket"], pending[0].value["tickets_ouverts"]
        print(f"{existing}\n\n--- Ticket à valider ---\nÉquipement  : {t['equipment_id']}\n"
              f"Titre       : {t['title']}\nDescription : {t['description']}\n")
        if not user:
            sys.exit("Ajouter --user \"Nom\" pour pouvoir approuver un ticket.")
        try:
            auth.check_password(user, getpass.getpass(f"Mot de passe de {user} : "))
        except auth.AuthError as e:
            sys.exit(f"Refusé : {e}")
        ok = input(f"{user}, taper OUI pour approuver ce contenu exact : ").strip() == "OUI"
        state = await graph.ainvoke(Command(resume={"approved": ok, "user": user}), config)

    print("\nOutils :", " → ".join(r["tool"] for r in state.get("results", [])) or "aucun")
    print("\n" + state["answer"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--user", default="", help="utilisateur qui approuve les tickets")
    p.add_argument("--image", default="", help="chemin d'une photo à joindre")
    a = p.parse_args()
    asyncio.run(main(a.question, a.user, a.image))
