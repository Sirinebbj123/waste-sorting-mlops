from waste_core.promotion import decider_promotion


def test_premier_modele_devient_champion() -> None:
    assert decider_promotion(None, 0.88)["promouvoir"] is True


def test_challenger_meilleur_est_promu() -> None:
    assert decider_promotion(0.90, 0.92)["promouvoir"] is True


def test_challenger_egal_ou_moins_bon_est_refuse() -> None:
    assert decider_promotion(0.90, 0.90)["promouvoir"] is False
    assert decider_promotion(0.90, 0.85)["promouvoir"] is False


def test_marge_exigee() -> None:
    assert decider_promotion(0.90, 0.905, marge=0.01)["promouvoir"] is False
    assert decider_promotion(0.90, 0.915, marge=0.01)["promouvoir"] is True


def test_sans_score_challenger_on_garde_le_champion() -> None:
    assert decider_promotion(0.90, None)["promouvoir"] is False
