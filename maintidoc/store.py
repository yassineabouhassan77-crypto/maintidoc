"""Accès à PGVector (PostgreSQL) via LlamaIndex : une table pour le texte/tableaux/légendes,
une table pour les images (vecteurs CLIP)."""
from __future__ import annotations

from functools import lru_cache

from llama_index.vector_stores.postgres import PGVectorStore

from .config import settings


def _store(table: str, dim: int) -> PGVectorStore:
    return PGVectorStore.from_params(
        host=settings.pg_host,
        port=str(settings.pg_port),
        user=settings.pg_user,
        password=settings.pg_password,
        database=settings.pg_database,
        table_name=table,
        embed_dim=dim,
        hnsw_kwargs={"hnsw_m": 16, "hnsw_ef_construction": 64, "hnsw_ef_search": 40,
                     "hnsw_dist_method": "vector_cosine_ops"},
    )


@lru_cache(maxsize=1)
def text_store() -> PGVectorStore:
    return _store(settings.text_table, settings.text_embed_dim)


@lru_cache(maxsize=1)
def image_store() -> PGVectorStore:
    return _store(settings.image_table, settings.clip_dim)


def delete_source(source: str) -> None:
    """Retire un document des deux tables (réindexer un PDF ne doit pas créer de doublons)."""
    import psycopg2

    conn = psycopg2.connect(host=settings.pg_host, port=settings.pg_port, user=settings.pg_user,
                            password=settings.pg_password, dbname=settings.pg_database)
    with conn, conn.cursor() as cur:
        for t in (settings.text_table, settings.image_table):
            cur.execute("SELECT to_regclass(%s)", (f'"data_{t}"',))
            if cur.fetchone()[0]:
                cur.execute(f"""DELETE FROM "data_{t}" WHERE metadata_->>'source' = %s""", (source,))
    conn.close()


def reset_tables() -> None:
    """Vide les deux tables (utile pour réindexer un nouveau PDF)."""
    import psycopg2

    conn = psycopg2.connect(host=settings.pg_host, port=settings.pg_port, user=settings.pg_user,
                            password=settings.pg_password, dbname=settings.pg_database)
    conn.autocommit = True
    with conn.cursor() as cur:
        for t in (settings.text_table, settings.image_table):
            # LlamaIndex préfixe les tables par "data_"
            cur.execute(f'DROP TABLE IF EXISTS "data_{t}" CASCADE;')
    conn.close()
    text_store.cache_clear()
    image_store.cache_clear()
