"""Surveillance de la dérive dans l'API : garde les 100 dernières photos et les compare
à la référence (photos d'entraînement) écrite par ml/src/evaluate/reference_derive.py."""

import json
from collections import deque
from functools import lru_cache
from pathlib import Path

from waste_core.derive import CARACTERISTIQUES, caracteristiques, comparer_ks

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "ml" / "reports" / "reference_derive.json"
FENETRE = 100  # nombre de photos récentes comparées
MINIMUM = 30  # en dessous, le test n'a pas de sens
SEUIL = 0.01  # p-valeur sous ce seuil = dérive

recentes = {c: deque(maxlen=FENETRE) for c in CARACTERISTIQUES}


@lru_cache(maxsize=1)
def reference() -> dict | None:
    if not REFERENCE.exists():
        return None
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


def ajouter_photo(image) -> None:
    for nom, valeur in caracteristiques(image).items():
        recentes[nom].append(valeur)


def etat_derive() -> dict:
    n = len(recentes["luminosite"])
    ref = reference()
    if ref is None:
        return {"statut": "pas de référence", "derive": False, "photos": n, "tests": {}}
    if n < MINIMUM:
        statut = f"pas assez de photos ({n}/{MINIMUM})"
        return {"statut": statut, "derive": False, "photos": n, "tests": {}}
    tests = {}
    for nom in CARACTERISTIQUES:
        d, p = comparer_ks(list(recentes[nom]), ref[nom])
        tests[nom] = {"statistique": round(d, 4), "p_valeur": round(p, 6)}
    derive = any(t["p_valeur"] < SEUIL for t in tests.values())
    statut = "dérive détectée" if derive else "pas de dérive"
    return {"statut": statut, "derive": derive, "photos": n, "seuil": SEUIL, "tests": tests}
