"""Données de maintenance (équipements, interventions, tickets) dans PostgreSQL.

Les lectures passent par une transaction en lecture seule ; create_ticket est la seule écriture."""
from __future__ import annotations

import re
from contextlib import closing
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor

from . import approvals
from .config import settings

ROLES_CREATION = ("technicien", "responsable")
MAX_TITLE, MAX_DESCRIPTION = 200, 4000


def connect():
    return psycopg2.connect(host=settings.pg_host, port=settings.pg_port, user=settings.pg_user,
                            password=settings.pg_password, dbname=settings.pg_database,
                            connect_timeout=5)


def _query(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    with closing(connect()) as conn:
        # Garantie côté PostgreSQL : toute écriture sur cette connexion est refusée.
        conn.set_session(readonly=True)
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]


def normalize_id(equipment_id: str) -> str:
    """« cmp-01 » et « CMP-01 » désignent le même équipement."""
    return equipment_id.strip().upper()


def known_equipment() -> list[str]:
    return [r["id"] for r in _query("SELECT id FROM equipements ORDER BY id")]


def unknown_equipment(equipment_id: str) -> str | None:
    """Message d'erreur si l'équipement n'existe pas, None sinon."""
    known = known_equipment()
    if normalize_id(equipment_id) in known:
        return None
    return f"Équipement inconnu : « {equipment_id} ». Équipements connus : {', '.join(known) or 'aucun'}."


def equipment_history(equipment_id: str) -> list[dict[str, Any]]:
    return _query("SELECT id, date, technicien, type, description, statut FROM interventions "
                  "WHERE equipment_id = %s ORDER BY date DESC, id DESC", (normalize_id(equipment_id),))


def open_tickets(equipment_id: str) -> list[dict[str, Any]]:
    # approval_token et content_hash sont internes : ils ne doivent pas sortir par les outils MCP.
    return _query("SELECT id, title, description, statut, created_by, created_at FROM tickets "
                  "WHERE equipment_id = %s AND statut = 'ouvert' ORDER BY created_at DESC, id DESC",
                  (normalize_id(equipment_id),))


def clean_ticket(equipment_id: str, title: str, description: str) -> tuple[str, str, str]:
    """Contenu normalisé : c'est lui qui est montré à l'humain, haché, puis enregistré."""
    if msg := unknown_equipment(equipment_id):
        raise ValueError(msg)
    eq, title, description = normalize_id(equipment_id), title.strip(), description.strip()
    # « CMP-03 : fuite » -> « Fuite » : l'équipement est déjà affiché à côté du titre
    short = re.sub(rf"^(?:{re.escape(eq)}\s*[:,–—-]\s*)+", "", title, flags=re.IGNORECASE)
    if short and short != title:
        title = short[0].upper() + short[1:]
    if not 0 < len(title) <= MAX_TITLE:
        raise ValueError(f"Titre obligatoire, {MAX_TITLE} caractères maximum.")
    if not 0 < len(description) <= MAX_DESCRIPTION:
        raise ValueError(f"Description obligatoire, {MAX_DESCRIPTION} caractères maximum.")
    return eq, title, description


def check_can_create(user: str) -> None:
    rows = _query("SELECT role FROM utilisateurs WHERE nom = %s", (user,))
    if not rows or rows[0]["role"] not in ROLES_CREATION:
        raise PermissionError(f"« {user} » n'est pas autorisé à créer des tickets.")


def create_ticket(equipment_id: str, title: str, description: str,
                  approval_token: str) -> tuple[dict[str, Any], bool]:
    """Renvoie (ticket, créé). Un appel répété renvoie le ticket existant, avec créé=False."""
    eq, title, description = clean_ticket(equipment_id, title, description)
    digest = approvals.content_hash(eq, title, description)
    user = approvals.verify_token(approval_token, digest)
    # droits relus à chaque appel : un droit retiré après l'approbation est bien pris en compte
    check_can_create(user)
    token_fp = approvals.fingerprint(approval_token)
    with closing(connect()) as conn, conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        # les index uniques arbitrent aussi deux appels simultanés
        cur.execute("INSERT INTO tickets (equipment_id, title, description, created_by, approval_token, content_hash) "
                    "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING "
                    "RETURNING id, equipment_id, title, statut, created_by, created_at",
                    (eq, title, description, user, token_fp, digest))
        if row := cur.fetchone():
            return dict(row), True
        cur.execute("SELECT id, equipment_id, title, statut, created_by, created_at FROM tickets "
                    "WHERE approval_token = %s OR (content_hash = %s AND statut = 'ouvert') "
                    "ORDER BY id DESC LIMIT 1", (token_fp, digest))
        return dict(cur.fetchone()), False
