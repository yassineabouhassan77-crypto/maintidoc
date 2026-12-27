"""Serveur MCP MaintiDoc : expose le RAG multimodal agentique (Étape 3).

Lancer :   python -m maintidoc.mcp_server
URL MCP :  http://127.0.0.1:8765/mcp
Tester  :  npx @modelcontextprotocol/inspector   (Transport : Streamable HTTP)
"""
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from maintidoc import maintenance
from maintidoc.agent import build_agent, run

# 127.0.0.1 par défaut : le serveur n'a pas d'authentification et lit des fichiers locaux
# (image_path), il ne doit donc pas être joignable depuis le réseau.
HOST = os.getenv("MCP_HOST", "127.0.0.1")
PORT = int(os.getenv("MCP_PORT", "8765"))

# stateless_http=True : chaque requête est indépendante (pas de session à maintenir)
mcp = FastMCP(name="maintidoc", host=HOST, port=PORT, stateless_http=True)
_agent = build_agent()


# Outil synchrone volontairement : FastMCP traite alors les appels un par un, ce qui évite de
# mélanger les sources de deux questions (agent.py les collecte dans une liste globale).
@mcp.tool()
def rag_multimodal(question: str, image_path: str = "") -> str:
    """Répond à une question technique à partir des manuels indexés (texte, tableaux, figures).

    Args:
        question: question du technicien
        image_path: chemin local d'une photo jointe (vide si aucune)

    Returns:
        réponse sourcée [document, p.N] + liste des sources
    """
    if image_path and not Path(image_path).is_file():
        raise ValueError(f"Image introuvable : {image_path}")
    res = run(_agent, question, image_path=image_path or None)
    # plusieurs passages peuvent venir de la même page : une seule ligne par source
    refs = dict.fromkeys(f"- {h.source}, p.{h.page} ({h.type})" for h in res["sources"])
    return f"{res['answer']}\n\nSources :\n" + ("\n".join(refs) or "- aucune")


def _unknown_equipment(equipment_id: str) -> str | None:
    """Message d'erreur si l'équipement n'existe pas, None sinon."""
    known = maintenance.known_equipment()
    if maintenance.normalize_id(equipment_id) in known:
        return None
    return f"Équipement inconnu : « {equipment_id} ». Équipements connus : {', '.join(known) or 'aucun'}."


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def get_equipment_history(equipment_id: str) -> str:
    """Historique des interventions de maintenance d'un équipement, de la plus récente à la plus ancienne.

    Args:
        equipment_id: identifiant de l'équipement, ex. CMP-01 (compresseur) ou CNV-02 (convoyeur)

    Returns:
        date, type (préventive/corrective), statut, technicien et description de chaque intervention
    """
    if msg := _unknown_equipment(equipment_id):
        return msg
    eq = maintenance.normalize_id(equipment_id)
    rows = maintenance.equipment_history(eq)
    if not rows:
        return f"{eq} : aucune intervention enregistrée."
    lines = [f"- {r['date']:%d/%m/%Y} | {r['type']} | {r['statut']} | {r['technicien']} : {r['description']}"
             for r in rows]
    return f"{eq} : {len(rows)} intervention(s)\n" + "\n".join(lines)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def get_open_tickets(equipment_id: str) -> str:
    """Tickets de maintenance actuellement ouverts sur un équipement, du plus récent au plus ancien.

    Args:
        equipment_id: identifiant de l'équipement, ex. CMP-01 (compresseur) ou CNV-02 (convoyeur)

    Returns:
        numéro, titre, date d'ouverture, auteur et description de chaque ticket ouvert
    """
    if msg := _unknown_equipment(equipment_id):
        return msg
    eq = maintenance.normalize_id(equipment_id)
    rows = maintenance.open_tickets(eq)
    if not rows:
        return f"{eq} : aucun ticket ouvert."
    lines = [f"- #{r['id']} {r['title']} (ouvert le {r['created_at']:%d/%m/%Y} par {r['created_by']}) : "
             f"{r['description']}" for r in rows]
    return f"{eq} : {len(rows)} ticket(s) ouvert(s)\n" + "\n".join(lines)


if __name__ == "__main__":
    print(f"Serveur MCP MaintiDoc : http://{HOST}:{PORT}/mcp", flush=True)
    mcp.run(transport="streamable-http")
