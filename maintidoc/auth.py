"""Connexion des utilisateurs : mots de passe hachés (scrypt) et sessions révocables stockées en base."""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
from contextlib import closing
from typing import Any

from . import maintenance

SESSION_HOURS = 12
CODE_MINUTES = 5
MIN_PASSWORD, MAX_PASSWORD = 10, 200
MAX_FAILURES, FAILURE_WINDOW = 5, 15 * 60  # par nom d'utilisateur

_SCRYPT = {"n": 2**15, "r": 8, "p": 1, "maxmem": 64 * 1024 * 1024, "dklen": 32}
_failures: dict[str, list[float]] = {}  # en mémoire : remis à zéro au redémarrage
_lock = threading.Lock()
_hashing = threading.Semaphore(4)  # scrypt prend 32 Mo par calcul


class AuthError(Exception):
    """Identifiants refusés. Le message ne dit jamais si le nom existe."""


class TooManyAttempts(AuthError):
    pass


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"{base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def _matches(password: str, stored: str) -> bool:
    salt, digest = (base64.b64decode(x) for x in stored.split("$"))
    with _hashing:
        return hmac.compare_digest(hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT), digest)


# vérifié quand le nom n'existe pas : le temps de réponse ne révèle pas les noms valides
_DUMMY = hash_password(secrets.token_hex(16))


def _fingerprint(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _execute(sql: str, params: tuple) -> int:
    with closing(maintenance.connect()) as conn, conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.rowcount


def set_password(user: str, password: str) -> None:
    """Change le mot de passe et ferme toutes les sessions de cet utilisateur."""
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        raise ValueError(f"Mot de passe : {MIN_PASSWORD} à {MAX_PASSWORD} caractères.")
    if not _execute("UPDATE utilisateurs SET password_hash = %s WHERE nom = %s", (hash_password(password), user)):
        raise ValueError(f"Utilisateur inconnu : « {user} ».")
    _execute("DELETE FROM sessions WHERE nom = %s", (user,))
    _execute("DELETE FROM codes_connexion WHERE nom = %s", (user,))


def check_password(user: str, password: str) -> dict[str, Any]:
    """Renvoie {nom, role}, ou lève AuthError."""
    now = time.time()
    with _lock:
        for name in [n for n, t in _failures.items() if t[-1] < now - FAILURE_WINDOW]:
            del _failures[name]
        # l'essai est compté avant le calcul : des essais simultanés ne contournent pas la limite
        tries = _failures.setdefault(user, [])
        tries[:] = [t for t in tries if t > now - FAILURE_WINDOW]
        if len(tries) >= MAX_FAILURES:
            raise TooManyAttempts("Trop d'essais. Réessaie dans 15 minutes.")
        tries.append(now)
    rows = maintenance._query("SELECT nom, role, password_hash FROM utilisateurs WHERE nom = %s", (user,))
    stored = rows[0]["password_hash"] if rows else None
    ok = len(password) <= MAX_PASSWORD and _matches(password, stored or _DUMMY)
    if not (ok and stored):
        raise AuthError("Nom ou mot de passe incorrect.")
    with _lock:
        _failures.pop(user, None)
    return {"nom": rows[0]["nom"], "role": rows[0]["role"]}


def login(user: str, password: str) -> dict[str, Any]:
    return _open_session(check_password(user, password))


def _open_session(account: dict[str, Any]) -> dict[str, Any]:
    token = secrets.token_urlsafe(32)
    _execute("DELETE FROM sessions WHERE expires_at < now()", ())
    _execute("INSERT INTO sessions (token_hash, nom, expires_at) VALUES (%s, %s, now() + make_interval(hours => %s))",
             (_fingerprint(token), account["nom"], SESSION_HOURS))
    return {**account, "token": token}


def new_code(user: str) -> str:
    """Code à usage unique ; un nouveau code annule le précédent."""
    code = base64.b32encode(secrets.token_bytes(10)).decode()  # 80 bits : impossible à deviner en 5 minutes
    _execute("DELETE FROM codes_connexion WHERE nom = %s OR expires_at < now()", (user,))
    _execute("INSERT INTO codes_connexion (code_hash, nom, expires_at) "
             "VALUES (%s, %s, now() + make_interval(mins => %s))", (_fingerprint(code), user, CODE_MINUTES))
    return code


def login_with_code(code: str) -> dict[str, Any]:
    with closing(maintenance.connect()) as conn, conn, conn.cursor() as cur:
        # supprimé et lu en une seule instruction : deux essais simultanés n'ouvrent qu'une session
        cur.execute("DELETE FROM codes_connexion c USING utilisateurs u WHERE c.code_hash = %s AND u.nom = c.nom "
                    "AND c.expires_at > now() RETURNING u.nom, u.role", (_fingerprint(code.strip().upper()),))
        row = cur.fetchone()
    if not row:
        raise AuthError("Code inconnu, déjà utilisé ou expiré.")
    return _open_session({"nom": row[0], "role": row[1]})


def session_user(token: str) -> dict[str, Any] | None:
    """Utilisateur de cette session ; le rôle est relu en base à chaque requête."""
    rows = maintenance._query("SELECT u.nom, u.role FROM sessions s JOIN utilisateurs u USING (nom) "
                              "WHERE s.token_hash = %s AND s.expires_at > now()", (_fingerprint(token),))
    return rows[0] if rows else None


def logout(token: str) -> None:
    _execute("DELETE FROM sessions WHERE token_hash = %s", (_fingerprint(token),))
