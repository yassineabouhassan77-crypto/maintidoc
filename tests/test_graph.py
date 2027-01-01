"""Choix des outils par l'assistant, avec un faux modèle et de faux outils."""
import asyncio

import pytest

from maintidoc import graph


class FauxOutil:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    async def ainvoke(self, args):
        self.calls.append(self.name)
        return f"texte de {self.name}"


@pytest.fixture
def ask(monkeypatch):
    def run(question, intention):
        class FauxModele:
            def __init__(self, **_):
                pass

            def with_structured_output(self, *_, **__):
                return self

            async def ainvoke(self, _):
                return graph.Analyse(intention=intention)

        monkeypatch.setattr(graph, "ChatOllama", FauxModele)
        calls = []
        tools = {n: FauxOutil(n, calls) for n in ("rag_multimodal", "get_equipment_history", "get_open_tickets")}
        out = asyncio.run(graph.build_graph(tools).ainvoke(
            {"question": question}, {"configurable": {"thread_id": "test"}}))
        return calls, out["answer"]
    return run


@pytest.mark.parametrize("intention", ["historique", "historique_et_tickets"])
def test_panne_sans_code_de_machine_cherchee_dans_les_manuels(ask, intention):
    calls, answer = ask("Le compresseur vibre trop, quelles sont les causes ?", intention)
    assert calls == ["rag_multimodal"]
    assert answer == f"texte de rag_multimodal\n\n{graph.HISTORY_HINT}"


def test_question_documentaire_sans_rappel(ask):
    assert ask("Que montre la figure 1 ?", "documentation") == (["rag_multimodal"], "texte de rag_multimodal")


@pytest.mark.parametrize("intention", ["tickets", "creation_ticket"])
def test_code_de_machine_toujours_demande(ask, intention):
    calls, answer = ask("Quels sont les tickets ouverts ?", intention)
    assert calls == [] and answer.startswith("Précise")
