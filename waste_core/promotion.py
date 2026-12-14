"""Règle de promotion du Model Registry : quand un challenger remplace-t-il le champion ?"""


def est_meilleur(score_challenger: float, score_champion: float | None, marge: float = 0.0) -> bool:
    """Vrai si le challenger fait strictement mieux que le champion + la marge.

    S'il n'y a pas encore de champion (None), le challenger gagne d'office.
    """
    if score_champion is None:
        return True
    return score_challenger > score_champion + marge
