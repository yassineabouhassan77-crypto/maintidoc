"""Données de démo maintenance : python scripts/seed_maintenance.py [--reset]

Crée les tables si besoin (rejoue docker/init.sql, idempotent) : inutile de recréer le conteneur.
Sans --reset, les interventions et tickets déjà présents ne sont pas modifiés.
"""
import argparse
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from psycopg2.extras import execute_values  # noqa: E402

from maintidoc.maintenance import connect  # noqa: E402

# (id, nom, famille) ; CNV-04 est une machine neuve : aucun historique, aucun ticket
EQUIPEMENTS = [
    ("CMP-01", "Compresseur d'air à vis n°1", "compresseur"),
    ("CMP-02", "Compresseur d'air à vis n°2", "compresseur"),
    ("CMP-03", "Compresseur d'air à vis n°3", "compresseur"),
    ("CNV-01", "Convoyeur à bande n°1", "convoyeur"),
    ("CNV-02", "Convoyeur à bande n°2", "convoyeur"),
    ("CNV-03", "Convoyeur à bande n°3", "convoyeur"),
    ("CNV-04", "Convoyeur à bande n°4", "convoyeur"),
]

# (nom, role) ; le rôle « lecteur » ne peut pas créer de ticket
UTILISATEURS = [
    ("K. Benali", "technicien"), ("S. Moreau", "technicien"), ("L. Haddad", "technicien"),
    ("M. Lefèvre", "technicien"), ("A. Diallo", "technicien"),
    ("C. Rousseau", "responsable"), ("P. Martin", "lecteur"),
]

# (equipment_id, date, technicien, type, description, statut)
INTERVENTIONS = [
    ("CMP-01", "2026-03-10", "K. Benali", "préventive", "Visite 2000 h : vidange d'huile, remplacement du filtre à huile et du filtre à air.", "terminée"),
    ("CMP-01", "2026-07-21", "S. Moreau", "corrective", "Arrêt sur température de refoulement haute (108 °C). Radiateur encrassé, nettoyage à l'air sec. Retour à 86 °C.", "terminée"),
    ("CMP-01", "2026-11-17", "K. Benali", "préventive", "Visite 4000 h : vidange, remplacement du séparateur air/huile, contrôle de la tension des courroies.", "terminée"),
    ("CMP-01", "2026-12-18", "S. Moreau", "corrective", "Température de refoulement à nouveau élevée (101 °C). Vanne thermostatique suspecte, pièce commandée.", "en cours"),
    ("CMP-02", "2026-04-14", "K. Benali", "préventive", "Visite 2000 h : vidange d'huile, remplacement des filtres, purge du réservoir.", "terminée"),
    ("CMP-02", "2026-09-02", "L. Haddad", "corrective", "Fuite d'huile au joint d'arbre du bloc vis. Joint remplacé, niveau complété, essai de 2 h sans fuite.", "terminée"),
    ("CMP-02", "2027-01-12", "K. Benali", "préventive", "Visite 4000 h : vidange, séparateur air/huile, contrôle de la soupape de sécurité.", "planifiée"),
    ("CMP-03", "2026-05-19", "L. Haddad", "préventive", "Contrôle annuel : soupape de sécurité, pressostat et serrage des connexions électriques.", "terminée"),
    ("CMP-03", "2026-10-06", "S. Moreau", "corrective", "Le compresseur ne passe plus en charge. Électrovanne d'aspiration grippée, remplacée.", "terminée"),
    ("CNV-01", "2026-02-24", "M. Lefèvre", "préventive", "Graissage des paliers, contrôle de la tension et du centrage de la bande.", "terminée"),
    ("CNV-01", "2026-06-15", "M. Lefèvre", "corrective", "Déport de la bande côté gauche. Réalignement du tambour de renvoi, remplacement de 2 rouleaux usés.", "terminée"),
    ("CNV-01", "2026-10-27", "A. Diallo", "préventive", "Graissage des paliers, vérification des arrêts d'urgence à câble, contrôle des racleurs.", "terminée"),
    ("CNV-02", "2026-03-31", "A. Diallo", "préventive", "Vidange du réducteur, contrôle de l'accouplement moteur et des carters de protection.", "terminée"),
    ("CNV-02", "2026-08-11", "A. Diallo", "corrective", "Déclenchement du relais thermique moteur. Roulement du tambour de tête bloqué, remplacé. Intensité revenue à 6,2 A.", "terminée"),
    ("CNV-02", "2026-12-21", "M. Lefèvre", "corrective", "Bruit anormal du réducteur. Prélèvement d'huile envoyé en analyse.", "en cours"),
    ("CNV-03", "2026-04-28", "M. Lefèvre", "préventive", "Contrôle de l'usure de la bande (épaisseur 7,5 mm), graissage, nettoyage des capteurs.", "terminée"),
    ("CNV-03", "2026-09-22", "A. Diallo", "corrective", "Déchirure de la bande sur 15 cm au niveau de la jonction. Jonction refaite par agrafage mécanique.", "terminée"),
    ("CNV-03", "2027-01-19", "M. Lefèvre", "préventive", "Remplacement de la bande complète et contrôle de l'alignement.", "planifiée"),
]

# (equipment_id, title, description, statut, created_by, created_at)
# CMP-03 n'a volontairement aucun ticket ouvert.
TICKETS = [
    ("CMP-01", "Température de refoulement élevée", "101 °C relevés en charge, seuil d'alarme à 105 °C. Remplacer la vanne thermostatique dès réception.", "ouvert", "S. Moreau", "2026-12-18 09:40+01"),
    ("CMP-01", "Manomètre de pression réseau illisible", "Cadran embué, lecture impossible depuis le poste. Prévoir un remplacement.", "ouvert", "K. Benali", "2026-11-17 15:10+01"),
    ("CMP-02", "Purge automatique du réservoir bloquée", "Condensats évacués à la main chaque jour en attendant la réparation.", "ouvert", "L. Haddad", "2026-12-09 08:25+01"),
    ("CMP-03", "Défaut de mise en charge", "Résolu par le remplacement de l'électrovanne d'aspiration.", "fermé", "S. Moreau", "2026-10-06 07:50+02"),
    ("CNV-01", "Racleur primaire usé", "Accumulation de produit sous le tambour de tête. Lame à remplacer.", "ouvert", "A. Diallo", "2026-10-27 11:30+01"),
    ("CNV-02", "Bruit anormal du réducteur", "Bruit métallique cyclique en charge. En attente du résultat d'analyse d'huile.", "ouvert", "M. Lefèvre", "2026-12-21 14:05+01"),
    ("CNV-03", "Bande à remplacer", "Jonction agrafée provisoire. Remplacement complet planifié le 19/01/2027.", "ouvert", "A. Diallo", "2026-09-22 16:45+02"),
]


def seed(reset: bool = False) -> str:
    # une seule transaction : en cas d'erreur, rien n'est modifié
    with closing(connect()) as conn, conn, conn.cursor() as cur:
        cur.execute((ROOT / "docker" / "init.sql").read_text(encoding="utf-8"))
        if reset:
            cur.execute("TRUNCATE interventions, tickets RESTART IDENTITY")
        # référentiels : seules les lignes manquantes sont ajoutées
        execute_values(cur, "INSERT INTO equipements (id, nom, famille) VALUES %s ON CONFLICT DO NOTHING", EQUIPEMENTS)
        execute_values(cur, "INSERT INTO utilisateurs (nom, role) VALUES %s ON CONFLICT DO NOTHING", UTILISATEURS)
        cur.execute("SELECT (SELECT count(*) FROM interventions), (SELECT count(*) FROM tickets)")
        n_int, n_tic = cur.fetchone()
        if n_int or n_tic:
            return (f"Déjà rempli ({n_int} interventions, {n_tic} tickets) : historique et tickets inchangés. "
                    "--reset efface tout et recharge la démo.")
        execute_values(cur, "INSERT INTO interventions (equipment_id, date, technicien, type, description, statut) "
                            "VALUES %s", INTERVENTIONS)
        execute_values(cur, "INSERT INTO tickets (equipment_id, title, description, statut, created_by, created_at) "
                            "VALUES %s", TICKETS)
    return f"{len(INTERVENTIONS)} interventions et {len(TICKETS)} tickets insérés."


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reset", action="store_true", help="effacer TOUS les tickets et interventions, puis recharger")
    print(seed(p.parse_args().reset))
