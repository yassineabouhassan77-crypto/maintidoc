"""Mise en forme d'un ticket avant sa validation (sans base ni LLM)."""
import pytest

from maintidoc import maintenance


@pytest.fixture(autouse=True)
def equipement_connu(monkeypatch):
    monkeypatch.setattr(maintenance, "known_equipment", lambda: ["CMP-03"])


@pytest.mark.parametrize("title, expected", [
    ("CMP-03 : Fuite d'huile", "Fuite d'huile"),
    ("cmp-03 - fuite d'huile", "Fuite d'huile"),
    ("CMP-03 : CMP-03 : fuite", "Fuite"),
    ("Fuite d'huile sur CMP-03", "Fuite d'huile sur CMP-03"),
    ("CMP-031 : fuite", "CMP-031 : fuite"),  # autre machine
    ("CMP-03 :", "CMP-03 :"),  # jamais de titre vide
])
def test_equipement_non_repete_dans_le_titre(title, expected):
    ticket = maintenance.clean_ticket("cmp-03", title, "Fuite sous le bloc vis.")
    assert ticket == ("CMP-03", expected, "Fuite sous le bloc vis.")
    # nettoyé deux fois (validation puis création) : le contenu approuvé doit rester identique
    assert maintenance.clean_ticket(*ticket) == ticket
