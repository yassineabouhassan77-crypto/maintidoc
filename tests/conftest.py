"""Base PostgreSQL jetable (Docker, port 5433) : les tests ne touchent jamais la base de l'application."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
# avant tout import de maintidoc : les réglages sont lus une seule fois
os.environ.update(PG_HOST="127.0.0.1", PG_PORT="5433", PG_USER="maintidoc", PG_PASSWORD="maintidoc",
                  PG_DATABASE="maintidoc", APPROVAL_SECRET="t" * 64)

import pytest  # noqa: E402

NAME = "maintidoc-pytest"
PASSWORD = "mot-de-passe-test"


@pytest.fixture(scope="session")
def database():
    subprocess.run(["docker", "run", "-d", "--rm", "--name", NAME, "-p", "127.0.0.1:5433:5432",
                    "-e", "POSTGRES_USER=maintidoc", "-e", "POSTGRES_PASSWORD=maintidoc",
                    "-e", "POSTGRES_DB=maintidoc", "pgvector/pgvector:pg16"], check=True, capture_output=True)
    try:
        from maintidoc import auth, maintenance
        from seed_maintenance import seed

        assert maintenance.settings.pg_port == 5433
        for _ in range(60):
            try:
                maintenance.connect().close()
                break
            except Exception:  # noqa: BLE001 — PostgreSQL démarre
                time.sleep(0.5)
        seed()
        for name in ("S. Moreau", "A. Diallo", "P. Martin"):
            auth.set_password(name, PASSWORD)
        yield
    finally:
        subprocess.run(["docker", "stop", NAME], capture_output=True)


@pytest.fixture(autouse=True)
def clean(database):
    from maintidoc import api, auth

    auth._failures.clear()
    api._pending.clear()
    api._busy.clear()
