"""Bot Telegram : un simple client de l'API, sans accès direct à la base ni au LLM.

Lancer (l'API et le serveur MCP doivent tourner) :  python -m maintidoc.telegram_bot

L'utilisateur relie son compte avec un code à usage unique obtenu dans l'interface, une fois connecté : son mot de
passe ne passe jamais par Telegram. Les questions et les réponses, elles, transitent par les serveurs de Telegram.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from typing import Any

import httpx

from . import config  # noqa: F401 — charge .env

log = logging.getLogger("maintidoc.bot")

API_URL = os.getenv("API_URL", f"http://127.0.0.1:{os.getenv('API_PORT', '8000')}")
MAX_MESSAGE = 4000  # Telegram refuse au-delà de 4096 caractères
HELP = ("Je réponds à partir des manuels, de l'historique et des tickets de maintenance.\n\n"
        "Pour relier ton compte : interface MaintiDoc → mode Assistant maintenance → « Code pour Telegram », "
        "puis envoie ici /start suivi du code.\n\n"
        "Ensuite, pose ta question, avec une photo si besoin. /deconnexion ferme la session.\n"
        "N'envoie jamais ton mot de passe ici.")


class Bot:
    def __init__(self, token: str, telegram: httpx.AsyncClient, api: httpx.AsyncClient):
        self._token, self._telegram, self._api = token, telegram, api
        self._sessions: dict[int, str] = {}  # chat → jeton de session, en mémoire seulement

    async def call(self, method: str, **params: Any) -> Any:
        r = await self._telegram.post(f"/bot{self._token}/{method}", json=params)
        body = r.json()
        if not body.get("ok"):
            raise RuntimeError(f"Telegram {method} : {body.get('description')}")
        return body["result"]

    async def say(self, chat: int, text: str, **params: Any) -> None:
        # sans parse_mode : le contenu des manuels est affiché tel quel
        parts = [text[i:i + MAX_MESSAGE] for i in range(0, len(text), MAX_MESSAGE)] or ["(réponse vide)"]
        for part in parts[:-1]:
            await self.call("sendMessage", chat_id=chat, text=part)
        await self.call("sendMessage", chat_id=chat, text=parts[-1], **params)

    async def ask_api(self, chat: int, path: str, **kwargs: Any) -> dict[str, Any] | None:
        """Appelle l'API au nom de l'utilisateur ; en cas de refus, le lui explique et renvoie None."""
        r = await self._api.post(path, headers={"Authorization": f"Bearer {self._sessions[chat]}"}, **kwargs)
        if r.status_code == 401:
            self._sessions.pop(chat, None)
            await self.say(chat, "Ta session a expiré. Relie de nouveau ton compte avec /start et un nouveau code.")
        elif r.is_error:
            detail = r.json().get("detail") if "json" in r.headers.get("content-type", "") else None
            await self.say(chat, detail if isinstance(detail, str) else "Demande refusée : question vide ou trop longue.")
        else:
            return r.json() if r.content else {}
        return None

    async def handle(self, update: dict[str, Any]) -> None:
        message = update.get("message") or update.get("callback_query", {}).get("message") or {}
        chat = message.get("chat", {})
        if chat.get("type") != "private":  # dans un groupe, tout le monde profiterait de la session d'un seul
            return
        try:
            if "callback_query" in update:
                await self.decide(chat["id"], update["callback_query"])
            else:
                await self.answer(chat["id"], message)
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            # le texte de l'exception peut contenir l'adresse Telegram, donc le jeton du bot
            log.error("Échec du traitement : %s", type(exc).__name__)
            try:
                await self.say(chat["id"], "Service indisponible pour le moment. Réessaie plus tard.")
            except (httpx.HTTPError, RuntimeError, ValueError):
                pass

    async def answer(self, chat: int, message: dict[str, Any]) -> None:
        text = (message.get("text") or message.get("caption") or "").strip()
        command, _, argument = text.partition(" ")
        if command == "/start" and argument:
            r = await self._api.post("/login/code", json={"code": argument.strip()})
            if r.is_error:
                await self.say(chat, "Code inconnu, déjà utilisé ou expiré. Demandes-en un nouveau dans l'interface.")
                return
            self._sessions[chat] = r.json()["token"]
            await self.say(chat, f"Compte relié : {r.json()['nom']} ({r.json()['role']}). Pose ta question.")
        elif command == "/deconnexion":
            if token := self._sessions.pop(chat, None):
                await self._api.post("/logout", headers={"Authorization": f"Bearer {token}"})
            await self.say(chat, "Session fermée.")
        elif command.startswith("/") or chat not in self._sessions:
            await self.say(chat, HELP)
        elif not text:
            await self.say(chat, "Écris ta question en texte, ou en légende de ta photo.")
        else:
            await self.question(chat, text, message.get("photo"))

    async def question(self, chat: int, text: str, photo: list[dict[str, Any]] | None) -> None:
        await self.call("sendChatAction", chat_id=chat, action="typing")
        files = None
        if photo:  # la dernière taille est la plus grande ; l'API vérifie et réencode l'image
            info = await self.call("getFile", file_id=photo[-1]["file_id"])
            image = await self._telegram.get(f"/file/bot{self._token}/{info['file_path']}")
            image.raise_for_status()
            files = {"photo": ("photo.jpg", image.content, "image/jpeg")}
        res = await self.ask_api(chat, "/questions", data={"question": text}, files=files)
        if res is None:
            return
        if res["statut"] == "repondu":
            await self.say(chat, res["reponse"])
            return
        t = res["ticket"]
        await self.say(chat, f"{res['tickets_ouverts']}\n\nTICKET À VALIDER\nÉquipement : {t['equipment_id']}\n"
                             f"Titre : {t['title']}\nDescription : {t['description']}",
                       reply_markup={"inline_keyboard": [[
                           {"text": "✅ Approuver", "callback_data": f"oui:{res['demande_id']}"},
                           {"text": "❌ Refuser", "callback_data": f"non:{res['demande_id']}"}]]})

    async def decide(self, chat: int, query: dict[str, Any]) -> None:
        await self.call("answerCallbackQuery", callback_query_id=query["id"])
        choice, _, demand = query.get("data", "").partition(":")
        if choice not in ("oui", "non") or not demand.isalnum():
            return
        if chat not in self._sessions:
            await self.say(chat, HELP)
            return
        # boutons retirés d'abord : pas de deuxième clic sur un ticket déjà traité
        await self.call("editMessageReplyMarkup", chat_id=chat, message_id=query["message"]["message_id"])
        res = await self.ask_api(chat, f"/tickets/{demand}/decision", json={"approuve": choice == "oui"})
        if res is not None:
            await self.say(chat, res["reponse"])

    async def run(self) -> None:
        me = await self.call("getMe")
        log.info("Bot @%s connecté. Ctrl+C pour arrêter.", me["username"])
        offset, tasks = 0, set()
        while True:
            try:
                updates = await self.call("getUpdates", offset=offset, timeout=30,
                                          allowed_updates=["message", "callback_query"])
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                log.warning("Telegram injoignable (%s), nouvel essai dans 5 s", type(exc).__name__)
                await asyncio.sleep(5)
                continue
            for u in updates:
                offset = u["update_id"] + 1
                # une réponse lente ne bloque pas les autres utilisateurs
                task = asyncio.create_task(self.handle(u))
                tasks.add(task)
                task.add_done_callback(tasks.discard)


async def main(token: str) -> None:
    async with (httpx.AsyncClient(base_url="https://api.telegram.org", timeout=60) as telegram,
                httpx.AsyncClient(base_url=API_URL, timeout=300) as api):
        await Bot(token, telegram, api).run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # il journalise les adresses, donc le jeton du bot
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not bot_token:
        sys.exit("TELEGRAM_BOT_TOKEN absent de .env : créer un bot avec @BotFather (voir README).")
    try:
        asyncio.run(main(bot_token))
    except KeyboardInterrupt:
        pass
    except (httpx.HTTPError, RuntimeError) as exc:
        sys.exit(f"Connexion à Telegram impossible ({type(exc).__name__}) : vérifier le jeton et le réseau.")
