"""Règle de promotion d'un modèle dans le Model Registry MLflow.

Sans MLflow : la règle est testée seule (tests/test_promotion.py) et réutilisée par
ml/src/registry/registre.py et par le flow d'entraînement continu (ml/flows/).
"""


def decider_promotion(
    score_champion: float | None,
    score_challenger: float | None,
    marge: float = 0.0,
) -> dict:
    """Le challenger remplace le champion seulement s'il fait strictement mieux (champion + marge).

    Renvoie {"promouvoir": bool, "raison": str}. Les scores sont des métriques « plus haut = mieux »
    (val_f1_macro pour le classifieur, val_mAP50 pour le détecteur).
    """
    if score_challenger is None:
        return {
            "promouvoir": False,
            "raison": "pas de score pour le challenger : on garde le champion",
        }
    if score_champion is None:
        return {"promouvoir": True, "raison": "aucun champion : le premier modèle devient champion"}
    seuil = score_champion + marge
    ecart = score_challenger - score_champion
    if score_challenger > seuil:
        return {
            "promouvoir": True,
            "raison": f"challenger {score_challenger:.4f} > champion {score_champion:.4f}"
            f" + marge {marge:.4f} (écart {ecart:+.4f})",
        }
    return {
        "promouvoir": False,
        "raison": f"challenger {score_challenger:.4f} <= champion {score_champion:.4f}"
        f" + marge {marge:.4f} (écart {ecart:+.4f}) : on garde le champion",
    }
