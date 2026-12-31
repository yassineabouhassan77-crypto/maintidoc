"""Droits dans l'interface Streamlit : qui peut indexer, vider l'index ou utiliser l'assistant."""
from conftest import PASSWORD, ROOT
from streamlit.testing.v1 import AppTest

from maintidoc import auth

ASSISTANT = "Assistant maintenance (LangGraph + MCP)"


def open_app(user=None):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    if user:
        at.text_input[0].set_value(user)
        at.text_input[1].set_value(PASSWORD)
        click(at, "Se connecter")
        assert any(user in m.value for m in at.markdown)
    assert not at.exception, at.exception
    return at


def labels(at):
    return [b.label for b in at.button] + [c.label for c in at.checkbox]


def click(at, text):
    next(b for b in at.button if text in b.label).click().run()


def has(at, text):
    return any(text in x for x in labels(at))


def test_sans_connexion_ni_indexation_ni_assistant():
    at = open_app()
    assert not has(at, "Indexer") and not has(at, "Effacer TOUS") and not at.chat_input[0].disabled
    at.radio[0].set_value(ASSISTANT).run()
    assert at.chat_input[0].disabled


def test_lecteur_ne_peut_pas_indexer():
    at = open_app("P. Martin")
    assert not has(at, "Indexer") and not has(at, "Effacer TOUS")


def test_technicien_indexe_sans_pouvoir_vider(monkeypatch):
    done = fake_indexing(monkeypatch)
    at = open_app("S. Moreau")
    assert has(at, "Indexer") and not has(at, "Effacer TOUS")
    click(at, "Indexer")
    assert done == ["attention_is_all_you_need.pdf"] and not at.exception


def test_responsable_vide_seulement_s_il_le_coche(monkeypatch):
    auth.set_password("C. Rousseau", PASSWORD)
    done = fake_indexing(monkeypatch)
    at = open_app("C. Rousseau")
    click(at, "Indexer")
    assert done == ["attention_is_all_you_need.pdf"]
    next(c for c in at.checkbox if "Effacer TOUS" in c.label).check().run()
    click(at, "Indexer")
    assert done[1:] == ["index vidé", "attention_is_all_you_need.pdf"]


def test_session_fermee_ailleurs():
    at = open_app("S. Moreau")
    auth.set_password("S. Moreau", PASSWORD)
    at.run()
    assert not has(at, "Indexer") and has(at, "Se connecter")


def test_mauvais_mot_de_passe():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.text_input[0].set_value("S. Moreau")
    at.text_input[1].set_value("mauvais-mot-de-passe")
    click(at, "Se connecter")
    assert "incorrect" in at.error[0].value and "token" not in at.session_state


def fake_indexing(monkeypatch):
    from maintidoc import ingestion, store
    done = []
    monkeypatch.setattr(ingestion, "ingest_pdf", lambda path, **_: done.append(path.name) or
                        {"pages": 1, "text_chunks": 1, "tables": 0, "images": 0})
    monkeypatch.setattr(store, "reset_tables", lambda: done.append("index vidé"))
    return done