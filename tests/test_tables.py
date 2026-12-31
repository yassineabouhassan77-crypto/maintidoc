"""Remise en forme des tableaux extraits des PDF (cas réels des manuels, sans base ni LLM)."""
import pytest

from maintidoc.ingestion import _clean_table, _join_lines, _to_markdown


@pytest.fixture(autouse=True)
def clean():
    """Remplace la fixture de conftest : ces tests n'ont pas besoin de PostgreSQL."""


def test_en_tete_fusionne_et_lignes_empilees():
    rows = _clean_table([["Model", "BLEU\nEN-DE EN-FR", None, "Cost"],
                         ["ByteNet", "23.75", "", ""],
                         ["Transformer (base model)\nTransformer (big)", "27.3\n28.4", "38.1\n41.0", "3.3\n2.3"]])
    assert rows == [["Model", "BLEU EN-DE", "BLEU EN-FR", "Cost"], ["ByteNet", "23.75", "", ""],
                    ["Transformer (base model)", "27.3", "38.1", "3.3"], ["Transformer (big)", "28.4", "41.0", "2.3"]]


def test_nombre_de_lignes_different_non_decoupe():
    # 2 modèles, 3 valeurs : on ne sait pas laquelle va avec lequel, on n'invente pas de correspondance
    rows = _clean_table([["Modèle", "Pression"], ["A\nB", "1\n2\n3"]])
    assert rows[1] == ["A / B", "1 / 2 / 3"]


def test_titre_de_page_pris_pour_l_en_tete():
    rows = _clean_table([["6. DÉPANN\nPR", None, "AGE TRAMCO", None, None],
                         [None, "PR", "OBLÈME", "CAUSE", "SOLUTION"],
                         ["", "Usure de courroie\naccélérée", None, "La courroie est trop serrée.", "Réduire la tension."],
                         [None, None, None, "La vitesse est trop élevée.", "Réduire la vitesse."]])
    assert rows == [["PROBLÈME", "CAUSE", "SOLUTION"],
                    ["Usure de courroie accélérée", "La courroie est trop serrée.", "Réduire la tension."],
                    ["Usure de courroie accélérée", "La vitesse est trop élevée.", "Réduire la vitesse."]]


def test_lignes_coupees_recollees():
    assert _join_lines("Valves not seated or\nincorrectly located.\nBelts slipping.") == \
        "Valves not seated or incorrectly located. / Belts slipping."


def test_barre_verticale_ne_casse_pas_le_tableau():
    md = _to_markdown(_clean_table([["A", "B"], ["x|y", "z"]]))
    assert md.splitlines()[2] == "|x/y|z|"


def test_tableau_vide():
    assert _clean_table([["", None], ["", ""]]) == []