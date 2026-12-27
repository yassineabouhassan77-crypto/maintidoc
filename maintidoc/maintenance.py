"""Données de maintenance (interventions, tickets) dans PostgreSQL : accès en LECTURE SEULE."""
from __future__ import annotations

from contextlib import closing
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor

from .config import settings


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
    """Équipements connus : ceux qui ont au moins une intervention ou un ticket."""
    rows = _query("SELECT equipment_id FROM interventions UNION SELECT equipment_id FROM tickets ORDER BY 1")
    return [r["equipment_id"] for r in rows]


def equipment_history(equipment_id: str) -> list[dict[str, Any]]:
    return _query("SELECT id, date, technicien, type, description, statut FROM interventions "
                  "WHERE equipment_id = %s ORDER BY date DESC, id DESC", (normalize_id(equipment_id),))


def open_tickets(equipment_id: str) -> list[dict[str, Any]]:
    # approval_token et content_hash sont internes : ils ne doivent pas sortir par les outils MCP.
    return _query("SELECT id, title, description, statut, created_by, created_at FROM tickets "
                  "WHERE equipment_id = %s AND statut = 'ouvert' ORDER BY created_at DESC, id DESC",
                  (normalize_id(equipment_id),))
