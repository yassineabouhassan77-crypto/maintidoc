"""Bot Telegram : la vraie API et la vraie base, face à un Telegram simulé."""
import asyncio
import json
import logging

import httpx
import pytest
from conftest import PASSWORD
from test_api import DRAFT, connect, fakes, photo, seen_photos, tickets  # noqa: F401 — fakes est une fixture

from maintidoc import api, auth
from maintidoc.telegram_bot import Bot

TOKEN = "123456:jeton-secret-du-bot"


class FakeTelegram:
    def __init__(self):
        self.calls, self.down = [], False

    def __call__(self, request):
        if self.down:
            raise httpx.ConnectError(f"échec vers {request.url}")
        if request.url.path.startswith("/file/"):
            return httpx.Response(200, content=photo())
        method = request.url.path.rsplit("/", 1)[-1]
        self.calls.append((method, json.loads(request.content)))
        return httpx.Response(200, json={"ok": True, "result": {"file_path": "photos/a.jpg"}})

    def texts(self, chat=1):
        return [p["text"] for m, p in self.calls if m == "sendMessage" and p["chat_id"] == chat]

    def buttons(self):
        rows = [p["reply_markup"]["inline_keyboard"][0] for _, p in self.calls if "reply_markup" in p]
        return [b["callback_data"] for b in rows[-1]] if rows else []


@pytest.fixture
def tg():
    return FakeTelegram()


@pytest.fixture
def bot(tg):
    return Bot(TOKEN, httpx.AsyncClient(transport=httpx.MockTransport(tg), base_url="https://api.telegram.org"),
               httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://api"))


def send(bot, text="", chat=1, kind="private", **extra):
    asyncio.run(bot.handle({"message": {"chat": {"id": chat, "type": kind}, "text": text, **extra}}))


def click(bot, data, chat=1):
    asyncio.run(bot.handle({"callback_query": {"id": "q", "data": data, "message": {
        "message_id": 7, "chat": {"id": chat, "type": "private"}}}}))


def link(bot, name="S. Moreau", chat=1):
    send(bot, f"/start {auth.new_code(name)}", chat)


def test_sans_compte_relie_rien_ne_part_vers_l_api(bot, tg):
    send(bot, "Quelle tension ?")
    click(bot, "oui:abc")
    assert all("/start" in t for t in tg.texts()) and len(tg.texts()) == 2


def test_code_a_usage_unique(bot, tg):
    code = auth.new_code("S. Moreau")
    send(bot, f"/start {code}")
    send(bot, f"/start {code}", chat=2)
    assert "S. Moreau" in tg.texts()[0] and "déjà utilisé" in tg.texts(2)[0] and 2 not in bot._sessions


def test_code_expire_ou_remplace(bot, tg):
    old = auth.new_code("S. Moreau")
    new = auth.new_code("S. Moreau")
    auth._execute("UPDATE codes_connexion SET expires_at = now() - interval '1 second'", ())
    for code in (old, new, "faux"):
        send(bot, f"/start {code}")
    assert not bot._sessions
    auth.new_code("S. Moreau")
    auth.set_password("S. Moreau", PASSWORD)  # annule aussi les codes
    from maintidoc.maintenance import _query
    assert not _query("SELECT 1 FROM codes_connexion WHERE nom = 'S. Moreau'")


def test_question_et_photo(bot, tg):
    link(bot)
    send(bot, "Quelle tension ?")
    send(bot, caption="Quelle pièce ?", photo=[{"file_id": "petite"}, {"file_id": "grande"}])
    assert tg.texts()[1:] == ["Réponse à : Quelle tension ?", "Réponse à : Quelle pièce ?"]
    assert ("getFile", {"file_id": "grande"}) in tg.calls and len(seen_photos) == 1


def test_groupe_ignore(bot, tg):
    link(bot)
    n = len(tg.calls)
    send(bot, "Quelle tension ?", kind="group")
    assert len(tg.calls) == n


def test_ticket_approuve_une_seule_fois(bot, tg):
    n = len(tickets())
    link(bot)
    send(bot, "Ouvre un ticket pour CMP-03 : fuite d'huile")
    assert DRAFT["description"] in tg.texts()[-1] and len(tickets()) == n
    yes, _ = tg.buttons()
    assert len(yes.encode()) <= 64  # limite de Telegram
    click(bot, yes)
    # selon l'ordre des tests, ce contenu peut déjà être ouvert : jamais de doublon
    assert "Ticket #" in tg.texts()[-1] and "S. Moreau" in tg.texts()[-1]
    after = len(tickets())
    click(bot, yes)
    assert "déjà traitée" in tg.texts()[-1] and len(tickets()) == after


def test_refus_et_bouton_d_un_autre(bot, tg):
    n = len(tickets())
    link(bot)
    link(bot, "A. Diallo", chat=2)
    send(bot, "Ouvre un ticket pour CMP-03 : fuite d'huile")
    yes, no = tg.buttons()
    click(bot, yes, chat=2)
    assert "inconnue" in tg.texts(2)[-1]
    click(bot, no)
    assert "refusée" in tg.texts()[-1] and len(tickets()) == n


def test_deconnexion_et_session_fermee(bot, tg):
    link(bot)
    token = bot._sessions[1]
    send(bot, "/deconnexion")
    assert auth.session_user(token) is None and 1 not in bot._sessions
    link(bot)
    auth.set_password("S. Moreau", PASSWORD)
    send(bot, "Quelle tension ?")
    assert "expiré" in tg.texts()[-1] and 1 not in bot._sessions


def test_message_long_decoupe(bot, tg):
    asyncio.run(bot.say(1, "x" * 9000))
    assert [len(t) for t in tg.texts()] == [4000, 4000, 1000]


def test_jeton_du_bot_absent_des_journaux(bot, tg, caplog):
    caplog.set_level(logging.INFO, logger="maintidoc.bot")
    link(bot)
    tg.down = True
    send(bot, "Quelle tension ?")
    assert "Échec" in caplog.text and TOKEN not in caplog.text


def test_code_par_l_api(bot, tg):
    from fastapi.testclient import TestClient
    client = TestClient(api.app)
    assert client.post("/codes").status_code == 401
    send(bot, f"/start {client.post('/codes', headers=connect(client)).json()['code'].lower()}")
    assert "Compte relié" in tg.texts()[-1]
