"""Définit le mot de passe d'un utilisateur existant (et ferme ses sessions).

python scripts/set_password.py "S. Moreau"
"""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maintidoc import auth  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    # jamais en argument : il resterait dans l'historique du terminal
    password = getpass.getpass(f"Nouveau mot de passe pour {sys.argv[1]} ({auth.MIN_PASSWORD} caractères minimum) : ")
    if password != getpass.getpass("Confirmer : "):
        sys.exit("Les deux saisies sont différentes : rien n'a été modifié.")
    try:
        auth.set_password(sys.argv[1], password)
    except ValueError as e:
        sys.exit(str(e))
    print("Mot de passe enregistré.")
