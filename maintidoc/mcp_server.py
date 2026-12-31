"""Serveur MCP MaintiDoc : expose le RAG multimodal agentique (Étape 3).

Lancer :   python -m maintidoc.mcp_server
URL MCP :  http://127.0.0.1:8765/mcp
Tester  :  npx @modelcontextprotocol/inspector   (Transport : Streamable HTTP)
"""
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from maintidoc import answers, maintenance, models
from maintidoc.agent import build_agent, run
from maintidoc.config import settings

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
        réponse sourcée [document, p.N] + extraits des sources qui la justifient
    """
    if image_path and not Path(image_path).is_file():
        raise ValueError(f"Image introuvable : {image_path}")
    res = run(_agent, question, image_path=image_path or None)
    if res["answer"] == answers.NOT_FOUND:
        return res["answer"]
    # réponse libre (repli) : pas d'extraits, on liste les passages consultés, une ligne par page
    refs = answers.quotes(res["points"]) or dict.fromkeys(f"{h.source}, p.{h.page} ({h.type})" for h in res["sources"])
    return f"{res['answer']}\n\nSources :\n" + ("\n".join(f"- {r}" for r in refs) or "- aucune")


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def get_equipment_history(equipment_id: str) -> str:
    """Historique des interventions de maintenance d'un équipement, de la plus récente à la plus ancienne.

    Args:
        equipment_id: identifiant de l'équipement, ex. CMP-01 (compresseur) ou CNV-02 (convoyeur)

    Returns:
        date, type (préventive/corrective), statut, technicien et description de chaque intervention
    """
    if msg := maintenance.unknown_equipment(equipment_id):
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
    if msg := maintenance.unknown_equipment(equipment_id):
        return msg
    eq = maintenance.normalize_id(equipment_id)
    rows = maintenance.open_tickets(eq)
    if not rows:
        return f"{eq} : aucun ticket ouvert."
    lines = [f"- #{r['id']} {r['title']} (ouvert le {r['created_at']:%d/%m/%Y} par {r['created_by']}) : "
             f"{r['description']}" for r in rows]
    return f"{eq} : {len(rows)} ticket(s) ouvert(s)\n" + "\n".join(lines)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> str:
    """Crée un ticket de maintenance déjà approuvé par un humain.

    Le jeton n'est valable que pour ce contenu exact : ne rien reformuler après l'approbation.
    Sans jeton fourni par un humain, demander une approbation ; ne jamais en inventer un.

    Args:
        equipment_id: identifiant de l'équipement, ex. CMP-01
        title: titre approuvé
        description: description approuvée
        approval_token: jeton remis par l'humain qui a approuvé ce contenu

    Returns:
        numéro du ticket créé, ou du ticket existant si la demande a déjà été traitée
    """
    t, created = maintenance.create_ticket(equipment_id, title, description, approval_token)
    status = "créé" if created else "déjà existant, aucun doublon créé"
    return (f"Ticket #{t['id']} {status} : {t['equipment_id']}, {t['title']} "
            f"({t['statut']}, le {t['created_at']:%d/%m/%Y} par {t['created_by']})")


if __name__ == "__main__":
    # chargés ici plutôt qu'à la première question, qui dépassait sinon le délai de 60 s de l'Inspector
    print("Chargement des modèles de recherche…", flush=True)
    models.text_embedder()
    models.clip_model()
    if settings.reranker_model:
        models.reranker()
    print(f"Serveur MCP MaintiDoc : http://{HOST}:{PORT}/mcp", flush=True)
    mcp.run(transport="streamable-http")
