"""RAG agentique avec LangChain : l'agent (Qwen via Ollama, tool-calling) choisit lui-même
quel outil de recherche utiliser, combien de fois, puis génère une réponse sourcée."""
from __future__ import annotations

import json
from typing import Any

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from .answers import NOT_FOUND
from .config import settings
from .models import GEN_OPTIONS
from .retrieval import Hit, format_context, search_by_image, search_images, search_text

# Les sources retrouvées pendant un tour d'agent sont collectées ici pour l'UI.
_collected: list[Hit] = []


def _collect(hits: list[Hit]) -> str:
    _collected.extend(hits)
    return format_context(hits) if hits else "Aucun résultat."


@tool
def recherche_documentaire(query: str) -> str:
    """Recherche sémantique générale dans le document (texte, tableaux et descriptions d'images).
    À utiliser en premier pour toute question technique."""
    return _collect(search_text(query, k=settings.top_k))


@tool
def recherche_tableaux(query: str) -> str:
    """Recherche uniquement dans les TABLEAUX du document (résultats chiffrés, comparaisons,
    scores, coûts, hyperparamètres, spécifications)."""
    return _collect(search_text(query, k=3, types=["table"]))


@tool
def recherche_images(query: str) -> str:
    """Recherche des FIGURES / SCHÉMAS / PHOTOS correspondant à une description textuelle
    (recherche CLIP texte→image). Renvoie la description de chaque image trouvée."""
    return _collect(search_images(query, k=3))


@tool
def recherche_par_image(image_path: str) -> str:
    """Trouve la figure du document la plus proche visuellement d'une image fournie par
    l'utilisateur (chemin local du fichier). À utiliser quand l'utilisateur envoie une photo."""
    return _collect(search_by_image(image_path, k=1))


TOOLS = [recherche_documentaire, recherche_tableaux, recherche_images, recherche_par_image]

SYSTEM = """Tu es MaintiDoc, un assistant documentaire agentique pour techniciens de maintenance.
Tu disposes d'outils de recherche dans un index PGVector multimodal. Méthode :
1. Analyse la question et choisis le ou les outils pertinents (tu peux en appeler plusieurs,
   reformuler la requête et relancer une recherche si les résultats sont insuffisants).
2. Questions chiffrées/comparatives → recherche_tableaux. Figures/schémas → recherche_images.
   Photo fournie par l'utilisateur → recherche_par_image.
3. Réponds UNIQUEMENT à partir des résultats des outils ; cite chaque information au format
   [document, p.N]. Si rien n'est trouvé, dis-le honnêtement.
4. Réponds dans la langue de l'utilisateur, de façon structurée, en 5 phrases maximum et sans répétition.
Tu ne pilotes aucun équipement et ne remplaces pas un technicien habilité."""


def build_agent(verbose: bool = False) -> AgentExecutor:
    llm = ChatOllama(model=settings.llm_model, base_url=settings.ollama_url, temperature=0.1,
                     reasoning=False, **GEN_OPTIONS)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])
    agent = create_tool_calling_agent(llm, TOOLS, prompt)
    return AgentExecutor(agent=agent, tools=TOOLS, verbose=verbose, max_iterations=6,
                         handle_parsing_errors=True, return_intermediate_steps=True)


def to_lc_history(history: list[dict], max_turns: int = 6) -> list:
    """Gestion du contexte : on ne garde que les derniers échanges."""
    msgs = []
    for m in history[-2 * max_turns:]:
        msgs.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
    return msgs


def run(agent: AgentExecutor, question: str, history: list[dict] | None = None,
        image_path: str | None = None) -> dict[str, Any]:
    _collected.clear()
    q = question
    if image_path:
        q += f"\n\n(L'utilisateur a joint une image : {image_path})"
    out = agent.invoke({"input": q, "chat_history": to_lc_history(history or [])})
    steps = [{"tool": a.tool, "input": a.tool_input if isinstance(a.tool_input, str) else json.dumps(a.tool_input)}
             for a, _ in out.get("intermediate_steps", [])]

    # Garde-fou : un petit modèle peut répondre de mémoire sans appeler d'outil (citations
    # inventées). Dans ce cas on force une recherche documentaire et une réponse fondée.
    from .rag import answer, respond

    if not steps:
        res = answer(question, image_path=image_path)
        res["steps"] = [{"tool": "recherche_documentaire (forcée)", "input": question}]
        if image_path:
            res["steps"].append({"tool": "recherche_par_image (forcée)", "input": image_path})
        return res
    # dédup des sources
    seen, sources = set(), []
    for h in _collected:
        key = (h.source, h.page, h.type, h.text[:60])
        if key not in seen:
            seen.add(key)
            sources.append(h)
    # L'agent choisit les recherches ; la réponse finale passe par le format vérifié. 8 sources tiennent dans num_ctx.
    detailed = question
    if history:  # « Et en EN-FR ? » : la requête écrite par l'agent dit de quoi il s'agit
        queries = dict.fromkeys(str(a.tool_input.get("query", "")) if isinstance(a.tool_input, dict) else a.tool_input
                                for a, _ in out["intermediate_steps"])
        detailed += f" (sujet précis : {' ; '.join(q for q in queries if q)})"
    note = ("\n\nL'utilisateur a joint une photo que tu ne vois pas. La figure trouvée est celle qui lui ressemble le plus : "
            "dis ce qu'elle représente, avec « probablement »." if image_path else "")
    res = respond(detailed, sources[:8], note)
    if res["answer"] == NOT_FOUND and not image_path:
        # la requête de l'agent peut être hors sujet (ex. mêlée au sujet précédent) : on cherche la question telle quelle
        res = answer(question)
        steps.append({"tool": "recherche_documentaire (forcée)", "input": question})
    return {**res, "steps": steps}
