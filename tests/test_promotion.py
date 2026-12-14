from waste_core.promotion import est_meilleur


def test_premier_modele_devient_champion():
    assert est_meilleur(0.80, None)


def test_meilleur_score_est_promu():
    assert est_meilleur(0.91, 0.90)


def test_score_egal_ou_moins_bon_est_refuse():
    assert not est_meilleur(0.90, 0.90)
    assert not est_meilleur(0.85, 0.90)


def test_la_marge_est_respectee():
    assert not est_meilleur(0.905, 0.90, marge=0.01)
    assert est_meilleur(0.92, 0.90, marge=0.01)
