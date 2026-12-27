-- Doit rester idempotent : rejoué par scripts/seed_maintenance.py sur une base existante.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS interventions (
    id           SERIAL PRIMARY KEY,
    equipment_id TEXT NOT NULL,
    date         DATE NOT NULL,
    technicien   TEXT NOT NULL,
    type         TEXT NOT NULL CHECK (type IN ('préventive', 'corrective')),
    description  TEXT NOT NULL,
    statut       TEXT NOT NULL CHECK (statut IN ('planifiée', 'en cours', 'terminée'))
);
CREATE INDEX IF NOT EXISTS interventions_equipment_idx ON interventions (equipment_id, date DESC);

CREATE TABLE IF NOT EXISTS tickets (
    id             SERIAL PRIMARY KEY,
    equipment_id   TEXT NOT NULL,
    title          TEXT NOT NULL,
    description    TEXT NOT NULL,
    statut         TEXT NOT NULL DEFAULT 'ouvert' CHECK (statut IN ('ouvert', 'fermé')),
    created_by     TEXT NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    approval_token TEXT,  -- étape 3.3 : approbation humaine de la création
    content_hash   TEXT   -- étape 3.3 : idempotence
);
CREATE INDEX IF NOT EXISTS tickets_equipment_idx ON tickets (equipment_id, statut);
