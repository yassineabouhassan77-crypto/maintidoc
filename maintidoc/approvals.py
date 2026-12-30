"""Approbation humaine des tickets : jeton signé (HMAC-SHA256) lié au contenu exact et à l'utilisateur.

Le jeton est émis hors du serveur MCP (scripts/approve_ticket.py) : aucun outil MCP ne permet
d'en obtenir un, l'agent ne peut donc pas approuver lui-même ses propres tickets.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

from .config import settings

TTL_SECONDS = 15 * 60


class ApprovalError(ValueError):
    """Jeton absent, falsifié, expiré ou émis pour un autre contenu."""


def content_hash(equipment_id: str, title: str, description: str) -> str:
    # JSON et non simple concaténation : ("ab", "c") et ("a", "bc") doivent donner des empreintes différentes
    data = json.dumps([equipment_id, title, description], ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _sign(body: str) -> str:
    if len(settings.approval_secret) < 32:
        raise RuntimeError("APPROVAL_SECRET absent ou trop court (32 caractères minimum) : voir .env.example")
    return hmac.new(settings.approval_secret.encode(), body.encode(), hashlib.sha256).hexdigest()


def issue_token(user: str, digest: str, ttl: int = TTL_SECONDS) -> str:
    """À n'appeler qu'après confirmation explicite d'un humain."""
    payload = {"user": user, "hash": digest, "exp": int(time.time()) + ttl, "nonce": secrets.token_hex(8)}
    # sans « = » final : le jeton se passe tel quel dans un argument clé=valeur
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return f"{body}.{_sign(body)}"


def verify_token(token: str, digest: str) -> str:
    """Renvoie l'utilisateur qui a approuvé ce contenu exact, ou lève ApprovalError."""
    body, _, signature = token.strip().partition(".")
    # la signature est vérifiée avant de décoder quoi que ce soit
    if not hmac.compare_digest(_sign(body).encode(), signature.encode()):
        raise ApprovalError("Jeton d'approbation absent ou invalide : un humain doit approuver ce ticket.")
    payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    if payload["hash"] != digest:
        raise ApprovalError("Le contenu du ticket diffère de celui approuvé : nouvelle approbation nécessaire.")
    if payload["exp"] < time.time():
        raise ApprovalError("Jeton d'approbation expiré : nouvelle approbation nécessaire.")
    return payload["user"]


def fingerprint(token: str) -> str:
    """Empreinte conservée en base à la place du jeton."""
    return hashlib.sha256(token.strip().encode()).hexdigest()
