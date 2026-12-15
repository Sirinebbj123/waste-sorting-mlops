"""Écrit la référence de la dérive : luminosité et contraste de 500 photos d'entraînement.

    python ml/src/evaluate/reference_derive.py

Lit   : ml/data/processed/trashnet/train/<classe>/*.jpg
Écrit : ml/reports/reference_derive.json (dans Git, copié dans l'image Docker)
"""

import json
import random
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from waste_core.derive import CARACTERISTIQUES, caracteristiques  # noqa: E402

DOSSIER = ROOT / "ml" / "data" / "processed" / "trashnet" / "train"
SORTIE = ROOT / "ml" / "reports" / "reference_derive.json"
TAILLE = 500


def main() -> None:
    photos = sorted(DOSSIER.rglob("*.jpg"))
    if not photos:
        raise SystemExit(f"Aucune photo dans {DOSSIER} : lance d'abord dvc pull")
    random.Random(42).shuffle(photos)
    valeurs = {c: [] for c in CARACTERISTIQUES}
    for chemin in photos[:TAILLE]:
        with Image.open(chemin) as image:
            for nom, v in caracteristiques(image).items():
                valeurs[nom].append(round(v, 4))
    SORTIE.write_text(json.dumps(valeurs), encoding="utf-8")
    for nom, liste in valeurs.items():
        print(f"{nom:11} : {len(liste)} photos, moyenne {sum(liste) / len(liste):.3f}")
    print("Référence écrite dans", SORTIE.relative_to(ROOT))


if __name__ == "__main__":
    main()