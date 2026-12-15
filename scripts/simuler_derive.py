"""Simule une dérive : envoie à l'API des photos ASSOMBRIES (comme une caméra mal éclairée).

    python scripts/simuler_derive.py --dossier ml/data/processed/trashnet/test
    python scripts/simuler_derive.py --dossier <photos> --facteur 1.0   # sans dérive

Puis : http://127.0.0.1:8000/derive et le tableau de bord Grafana.
"""

import argparse
import io
import random
from pathlib import Path

from generer_trafic import envoyer
from PIL import Image, ImageEnhance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--dossier", required=True)
    parser.add_argument("--nombre", type=int, default=40)
    parser.add_argument("--facteur", type=float, default=0.35, help="1.0 = photo inchangée")
    args = parser.parse_args()

    photos = sorted(Path(args.dossier).rglob("*.jpg"))
    random.Random(0).shuffle(photos)
    for i, chemin in enumerate(photos[: args.nombre], start=1):
        with Image.open(chemin) as image:
            sombre = ImageEnhance.Brightness(image.convert("RGB")).enhance(args.facteur)
        tampon = io.BytesIO()
        sombre.save(tampon, format="JPEG")
        statut, _ = envoyer(args.url, chemin.name, tampon.getvalue(), "image/jpeg")
        print(f"{i:>3}  {chemin.name}  -> {statut}")
    print(f"Résultat : {args.url}/derive")


if __name__ == "__main__":
    main()
