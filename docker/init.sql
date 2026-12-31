-- Doit rester idempotent : rejoué par scripts/seed_maintenance.py sur une base existante.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS equipements (
    id      TEXT PRIMARY KEY,
    nom     TEXT NOT NULL,
    famille TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS utilisateurs (
    nom  TEXT PRIMARY KEY,
    role TEXT NOT NULL CHECK (role IN ('technicien', 'responsable', 'lecteur'))
);

-- NULL = pas de mot de passe : connexion impossible (scripts/set_password.py)
ALTER TABLE utilisateurs ADD COLUMN IF NOT EXISTS password_hash TEXT;

CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,  -- empreinte SHA-256 du jeton de session, jamais le jeton lui-même
    nom        TEXT NOT NULL REFERENCES utilisateurs (nom) ON DELETE CASCADE,
    expires_at TIMESTAMPTZ NOT NULL
);

-- Codes à usage unique pour relier un autre client (bot Telegram) sans y taper son mot de passe
CREATE TABLE IF NOT EXISTS codes_connexion (
    code_hash  TEXT PRIMARY KEY,
    nom        TEXT NOT NULL REFERENCES utilisateurs (nom) ON DELETE CASCADE,
    expires_at TIMESTAMPTZ NOT NULL
);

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
    approval_token TEXT,  -- empreinte SHA-256 du jeton d'approbation, jamais le jeton lui-même
    content_hash   TEXT   -- empreinte SHA-256 de (equipment_id, title, description)
);
CREATE INDEX IF NOT EXISTS tickets_equipment_idx ON tickets (equipment_id, statut);
-- Idempotence : un jeton ne crée qu'un ticket, et un même contenu n'est ouvert qu'une fois
-- (il peut être recréé après fermeture, avec une nouvelle approbation).
CREATE UNIQUE INDEX IF NOT EXISTS tickets_approval_uniq ON tickets (approval_token);
CREATE UNIQUE INDEX IF NOT EXISTS tickets_open_content_uniq ON tickets (content_hash) WHERE statut = 'ouvert';
