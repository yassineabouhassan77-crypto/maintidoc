"""Approbation humaine d'un ticket : affiche le contenu exact, demande confirmation, émet le jeton.

python scripts/approve_ticket.py --user "S. Moreau" --equipment CMP-01 --title "..." --description "..."
"""
import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maintidoc import approvals, auth, maintenance  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--user", required=True, help="utilisateur qui approuve")
    p.add_argument("--equipment", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--description", required=True)
    a = p.parse_args()

    try:
        eq, title, description = maintenance.clean_ticket(a.equipment, a.title, a.description)
        maintenance.check_can_create(a.user)
        auth.check_password(a.user, getpass.getpass(f"Mot de passe de {a.user} : "))
    except (ValueError, PermissionError, auth.AuthError) as e:
        sys.exit(f"Refusé : {e}")

    print(f"Équipement  : {eq}\nTitre       : {title}\nDescription : {description}\nApprouvé par: {a.user}\n")
    if input("Taper OUI pour approuver ce contenu exact : ").strip() != "OUI":
        sys.exit("Annulé : aucun jeton émis.")
    print(f"\nJeton (valable {approvals.TTL_SECONDS // 60} min) :")
    print(approvals.issue_token(a.user, approvals.content_hash(eq, title, description)))
