"""API et connexion : pytest tests/   (Docker doit tourner ; ni Ollama ni serveur MCP nécessaires)

Le LLM est remplacé, mais la base, les mots de passe, les jetons d'approbation et la création de tickets sont réels.
"""
import io

import pytest
from conftest import PASSWORD
from fastapi.testclient import TestClient
from PIL import Image

from maintidoc import api, auth, graph, maintenance

DRAFT = {"equipment_id": "CMP-03", "title": "Fuite d'huile", "description": "Sous le bloc vis."}


class Tool:
    def __init__(self, fn):
        self.fn = fn

    async def ainvoke(self, args):
        return self.fn(**args)


class FakeLLM:
    """Remplace ChatOllama : « ticket » → création, sinon documentation."""
    def __init__(self, **_):
        self.schema = None

    def with_structured_output(self, schema, **_):
        self.schema = schema
        return self

    async def ainvoke(self, prompt):
        if self.schema is graph.Analyse:
            asked = prompt.rsplit("Demande :", 1)[-1]
            return graph.Analyse(intention="creation_ticket" if "ticket" in asked else "documentation")
        return graph.Brouillon(title=DRAFT["title"], description=DRAFT["description"])


seen_photos = []


def fake_rag(question, image_path=""):
    if image_path:
        with Image.open(image_path) as img:
            seen_photos.append((image_path, img.format, dict(img.getexif())))
    if question == "panne":
        raise SystemError("mot de passe interne : secret123")
    return f"Réponse à : {question}"


def create(**args):
    row, created = maintenance.create_ticket(**args)
    return f"Ticket #{row['id']} {'créé' if created else 'déjà existant'} par {row['created_by']}"


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    tools = {"rag_multimodal": Tool(fake_rag), "get_open_tickets": Tool(lambda equipment_id: "aucun"),
             "get_equipment_history": Tool(lambda equipment_id: "aucune"), "create_ticket": Tool(create)}

    async def load():
        return tools

    monkeypatch.setattr(graph, "load_tools", load)
    monkeypatch.setattr(graph, "ChatOllama", FakeLLM)
    seen_photos.clear()


@pytest.fixture
def client():
    return TestClient(api.app)


def connect(client, name="S. Moreau", password=PASSWORD):
    r = client.post("/login", json={"nom": name, "mot_de_passe": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def tickets():
    return maintenance._query("SELECT * FROM tickets ORDER BY id")


def ask_ticket(client, headers, text="Ouvre un ticket pour CMP-03 : fuite d'huile"):
    r = client.post("/questions", data={"question": text}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------- connexion

@pytest.mark.parametrize("method,path", [("get", "/moi"), ("post", "/logout"), ("post", "/questions"),
                                         ("post", "/tickets/x/decision")])
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer faux"}, {"Authorization": "Basic YTpi"}])
def test_connexion_exigee(client, method, path, headers):
    body = {"data": {"question": "x"}} if path == "/questions" else {"json": {"approuve": True}} if "ticket" in path else {}
    assert getattr(client, method)(path, headers=headers, **body).status_code == 401


def test_login_et_logout(client):
    h = connect(client)
    assert client.get("/moi", headers=h).json() == {"nom": "S. Moreau", "role": "technicien"}
    assert client.post("/logout", headers=h).status_code == 204
    assert client.get("/moi", headers=h).status_code == 401


def test_meme_message_si_nom_inconnu_ou_sans_mot_de_passe(client):
    replies = {client.post("/login", json={"nom": n, "mot_de_passe": "mauvais-mot-de-passe"}).text
               for n in ("S. Moreau", "Inconnu", "K. Benali", "' OR 1=1 --")}  # K. Benali n'a pas de mot de passe
    assert len(replies) == 1


def test_blocage_apres_cinq_echecs(client):
    codes = [client.post("/login", json={"nom": "A. Diallo", "mot_de_passe": f"essai-numero-{i}"}).status_code
             for i in range(6)]
    assert codes == [401] * 5 + [429]
    assert client.post("/login", json={"nom": "A. Diallo", "mot_de_passe": PASSWORD}).status_code == 429
    connect(client, "S. Moreau")  # les autres ne sont pas bloqués


def test_secrets_jamais_en_clair_dans_la_base(client):
    token = connect(client)["Authorization"].split()[1]
    dump = str(maintenance._query("SELECT * FROM utilisateurs") + maintenance._query("SELECT * FROM sessions"))
    assert PASSWORD not in dump and token not in dump


def test_changer_le_mot_de_passe_ferme_les_sessions(client):
    h = connect(client, "A. Diallo")
    auth.set_password("A. Diallo", PASSWORD)
    assert client.get("/moi", headers=h).status_code == 401


def test_session_expiree(client):
    h = connect(client)
    auth._execute("UPDATE sessions SET expires_at = now() - interval '1 second'", ())
    assert client.get("/moi", headers=h).status_code == 401


def test_mot_de_passe_trop_court():
    with pytest.raises(ValueError):
        auth.set_password("S. Moreau", "court")


# ---------------------------------------------------------------- questions

def test_question(client):
    r = client.post("/questions", data={"question": "Quelle tension ?"}, headers=connect(client)).json()
    assert r["statut"] == "repondu" and r["reponse"] == "Réponse à : Quelle tension ?" and r["outils"] == ["rag_multimodal"]


@pytest.mark.parametrize("text", ["", "x" * 2001])
def test_question_vide_ou_trop_longue(client, text):
    assert client.post("/questions", data={"question": text}, headers=connect(client)).status_code == 422


def test_une_question_a_la_fois(client):
    h = connect(client)
    api._busy.add("S. Moreau")
    assert client.post("/questions", data={"question": "x"}, headers=h).status_code == 429


def photo(size=(3000, 1000), fmt="JPEG", **kw):
    buf = io.BytesIO()
    Image.new("RGB", size, "red").save(buf, fmt, **kw)
    return buf.getvalue()


def test_photo_nettoyee_puis_supprimee(client):
    import os
    exif = Image.Exif()
    exif[0x010E] = "position GPS privée"
    r = client.post("/questions", data={"question": "photo ?"}, headers=connect(client),
                    files={"photo": ("../../pirate.py", photo(exif=exif), "image/jpeg")})
    assert r.status_code == 200, r.text
    path, fmt, meta = seen_photos[0]
    assert fmt == "JPEG" and not meta and "pirate" not in path and not os.path.exists(path)


@pytest.mark.parametrize("data,code", [(b"<?php system('x'); ?>", 415), (photo(fmt="GIF"), 415),
                                       (photo((8000, 6000), "PNG"), 413), (b"x" * (9 * 1024 * 1024), 413)])
def test_photo_refusee(client, data, code):
    r = client.post("/questions", data={"question": "x"}, headers=connect(client), files={"photo": ("a.jpg", data)})
    assert r.status_code == code and not seen_photos


def test_panne_interne_sans_detail(client, monkeypatch):
    async def broken():
        raise RuntimeError("mot de passe interne : secret123")
    monkeypatch.setattr(graph, "load_tools", broken)
    r = client.post("/questions", data={"question": "x"}, headers=connect(client))
    assert r.status_code == 503 and "secret123" not in r.text


# ---------------------------------------------------------------- tickets

def test_ticket_approuve_par_la_personne_connectee(client):
    h, n = connect(client), len(tickets())
    p = ask_ticket(client, h)
    assert p["statut"] == "a_valider" and p["ticket"] == DRAFT and len(tickets()) == n
    url = f"/tickets/{p['demande_id']}/decision"
    # un nom glissé dans la requête est ignoré
    r = client.post(url, json={"approuve": True, "user": "C. Rousseau", "nom": "C. Rousseau"}, headers=h)
    assert r.status_code == 200, r.text
    row = tickets()[-1]
    assert len(tickets()) == n + 1 and row["created_by"] == "S. Moreau" and row["title"] == DRAFT["title"]
    assert client.post(url, json={"approuve": True}, headers=h).status_code == 404  # déjà traitée
    assert len(tickets()) == n + 1


def test_refus(client):
    h, n = connect(client), len(tickets())
    p = ask_ticket(client, h)
    r = client.post(f"/tickets/{p['demande_id']}/decision", json={"approuve": False}, headers=h)
    assert "refusée" in r.json()["reponse"] and len(tickets()) == n


@pytest.mark.parametrize("value", ["oui", "true", 1, None])
def test_approbation_ambigue(client, value):
    h, n = connect(client), len(tickets())
    p = ask_ticket(client, h)
    r = client.post(f"/tickets/{p['demande_id']}/decision", json={"approuve": value}, headers=h)
    assert r.status_code == 422 and len(tickets()) == n


def test_impossible_d_approuver_la_demande_d_un_autre(client):
    n = len(tickets())
    p = ask_ticket(client, connect(client))
    r = client.post(f"/tickets/{p['demande_id']}/decision", json={"approuve": True}, headers=connect(client, "A. Diallo"))
    assert r.status_code == 404 and len(tickets()) == n


def test_lecteur_ne_peut_pas_creer(client):
    h, n = connect(client, "P. Martin"), len(tickets())
    p = ask_ticket(client, h)
    r = client.post(f"/tickets/{p['demande_id']}/decision", json={"approuve": True}, headers=h)
    assert "pas autorisé" in r.json()["reponse"] and len(tickets()) == n


def test_demande_expiree(client):
    h, n = connect(client), len(tickets())
    p = ask_ticket(client, h)
    api._pending[p["demande_id"]]["expires"] = 0
    r = client.post(f"/tickets/{p['demande_id']}/decision", json={"approuve": True}, headers=h)
    assert r.status_code == 404 and len(tickets()) == n
