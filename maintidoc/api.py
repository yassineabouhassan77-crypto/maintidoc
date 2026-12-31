"""API REST de MaintiDoc (étape 4) : connexion, questions, validation des tickets.

Lancer (le serveur MCP doit tourner) :  python -m maintidoc.api
Documentation interactive            :  http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import io
import logging
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, StrictBool

from . import auth
from .graph import arun_turn

log = logging.getLogger(__name__)

HOST = os.getenv("API_HOST", "127.0.0.1")
PORT = int(os.getenv("API_PORT", "8000"))
MAX_PHOTO_BYTES = 8 * 1024 * 1024
MAX_PHOTO_PIXELS = 40_000_000
PENDING_SECONDS = 15 * 60
# dossier lu aussi par le serveur MCP
PHOTO_DIR = Path(os.getenv("PHOTO_DIR", tempfile.gettempdir()))

app = FastAPI(title="MaintiDoc", description="Assistant documentaire pour techniciens de maintenance.")
bearer = HTTPBearer(auto_error=False)

# État en mémoire, donc un seul processus : un redémarrage annule les tickets en attente, sans rien créer.
_saver = InMemorySaver()
_pending: dict[str, dict[str, Any]] = {}  # demande_id → {user, ticket, expires}
_busy: set[str] = set()


class Identifiants(BaseModel):
    nom: str = Field(min_length=1, max_length=100)
    mot_de_passe: str = Field(min_length=1, max_length=auth.MAX_PASSWORD)


class Session(BaseModel):
    token: str
    nom: str
    role: str
    expire_dans: int = Field(description="secondes")


class Utilisateur(BaseModel):
    nom: str
    role: str


class Ticket(BaseModel):
    equipment_id: str
    title: str
    description: str


class Reponse(BaseModel):
    statut: Literal["repondu", "a_valider"]
    reponse: str = ""
    outils: list[str] = []
    # seulement si statut = a_valider : rien n'est créé avant POST /tickets/{demande_id}/decision
    demande_id: str | None = None
    ticket: Ticket | None = None
    tickets_ouverts: str = ""


class Decision(BaseModel):
    approuve: StrictBool  # « oui » ou 1 ne valent pas une approbation


def session(cred: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> dict[str, Any]:
    user = auth.session_user(cred.credentials) if cred else None
    if not user:
        raise HTTPException(401, "Connexion requise.", headers={"WWW-Authenticate": "Bearer"})
    return {**user, "token": cred.credentials}


User = Annotated[dict[str, Any], Depends(session)]


@app.middleware("http")
async def limiter_taille(request: Request, call_next):
    """Refuse un corps trop gros avant de le lire, donc aussi avant la connexion."""
    length = request.headers.get("content-length", "")
    if "transfer-encoding" in request.headers and not length:
        return JSONResponse({"detail": "Content-Length obligatoire."}, 411)
    if length.isdigit() and int(length) > MAX_PHOTO_BYTES + 100_000:
        return JSONResponse({"detail": "Requête trop lourde (photo de 8 Mo maximum)."}, 413)
    return await call_next(request)


@app.get("/sante")
def sante() -> dict[str, str]:
    return {"statut": "ok"}


@app.post("/login")
def login(ids: Identifiants) -> Session:
    try:
        account = auth.login(ids.nom, ids.mot_de_passe)
    except auth.TooManyAttempts as exc:
        raise HTTPException(429, str(exc)) from None
    except auth.AuthError as exc:
        raise HTTPException(401, str(exc)) from None
    return Session(**account, expire_dans=auth.SESSION_HOURS * 3600)


@app.post("/logout", status_code=204)
def logout(user: User) -> None:
    auth.logout(user["token"])


@app.get("/moi")
def moi(user: User) -> Utilisateur:
    return Utilisateur(**user)


def _save_photo(data: bytes) -> Path:
    """Réencode la photo : seule une vraie image, sans métadonnées ni nom fourni par l'utilisateur, touche le disque."""
    if len(data) > MAX_PHOTO_BYTES:
        raise HTTPException(413, "Photo trop lourde (8 Mo maximum).")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as img:
            if img.width * img.height > MAX_PHOTO_PIXELS:  # lu dans l'en-tête, avant de décompresser
                raise HTTPException(413, "Photo trop grande (40 mégapixels maximum).")
            img = ImageOps.exif_transpose(img).convert("RGB")  # orientation du téléphone
            img.thumbnail((2000, 2000))
            path = PHOTO_DIR / f"maintidoc_{uuid.uuid4().hex}.jpg"
            img.save(path, "JPEG", quality=90)
            return path
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(415, "Photo illisible : JPEG ou PNG attendu.") from None


def _purge() -> None:
    now = time.time()
    for key in [k for k, p in _pending.items() if p["expires"] < now]:
        del _pending[key]
        _saver.delete_thread(key)


async def _turn(payload: Any, thread_id: str) -> dict[str, Any]:
    try:
        return await arun_turn(payload, thread_id, _saver)
    except Exception:  # noqa: BLE001 — le détail reste dans le journal, pas dans la réponse
        log.exception("Échec du graphe")
        _saver.delete_thread(thread_id)
        raise HTTPException(503, "Assistant indisponible : vérifier le serveur MCP, Ollama et PostgreSQL.") from None


def _answer(state: dict[str, Any]) -> Reponse:
    return Reponse(statut="repondu", reponse=state["answer"], outils=[r["tool"] for r in state.get("results", [])])


@app.post("/questions")
async def poser_question(user: User, question: Annotated[str, Form(min_length=1, max_length=2000)],
                         photo: UploadFile | None = None) -> Reponse:
    _purge()
    if user["nom"] in _busy:  # chaque question occupe le LLM plusieurs secondes
        raise HTTPException(429, "Une question est déjà en cours : attends sa réponse.")
    _busy.add(user["nom"])
    path = None
    try:
        if photo is not None:
            path = await run_in_threadpool(_save_photo, await photo.read(MAX_PHOTO_BYTES + 1))
        thread_id = uuid.uuid4().hex
        state = await _turn({"question": question, "image_path": str(path or "")}, thread_id)
    finally:
        _busy.discard(user["nom"])
        if path:
            path.unlink(missing_ok=True)
    if interrupts := state.get("__interrupt__"):
        value = interrupts[0].value
        _pending[thread_id] = {"user": user["nom"], "expires": time.time() + PENDING_SECONDS}
        return Reponse(statut="a_valider", demande_id=thread_id, ticket=Ticket(**value["ticket"]),
                       tickets_ouverts=value["tickets_ouverts"])
    _saver.delete_thread(thread_id)
    return _answer(state)


@app.post("/tickets/{demande_id}/decision")
async def decider(demande_id: str, decision: Decision, user: User) -> Reponse:
    """Approuve ou refuse le ticket affiché. L'approbateur est la personne connectée, jamais un nom envoyé."""
    _purge()
    if _pending.get(demande_id, {}).get("user") != user["nom"]:
        raise HTTPException(404, "Demande inconnue, expirée ou déjà traitée.")
    del _pending[demande_id]  # avant l'appel : un double clic ne passe pas deux fois
    state = await _turn(Command(resume={"approved": decision.approuve, "user": user["nom"]}), demande_id)
    _saver.delete_thread(demande_id)
    return _answer(state)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
