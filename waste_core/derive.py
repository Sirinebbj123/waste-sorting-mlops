"""Dérive des données : les photos reçues ressemblent-elles aux photos d'entraînement ?

Pour chaque photo, 2 caractéristiques simples : la luminosité et le contraste (en gris, 0 à 1).
On compare la distribution des photos récentes à celle des photos d'entraînement avec le
test de Kolmogorov-Smirnov (KS) : il mesure l'écart maximal entre les deux courbes cumulées.
Une p-valeur sous 0,01 veut dire : « ces deux groupes ne viennent pas de la même distribution ».
"""

import math

import numpy as np
from PIL import Image

CARACTERISTIQUES = ("luminosite", "contraste")


def caracteristiques(image: Image.Image) -> dict[str, float]:
    gris = np.asarray(image.convert("L").resize((128, 128)), dtype=np.float32) / 255
    return {"luminosite": float(gris.mean()), "contraste": float(gris.std())}


def comparer_ks(a, b) -> tuple[float, float]:
    """Test de Kolmogorov-Smirnov à deux échantillons. Renvoie (statistique D, p-valeur)."""
    a, b = np.sort(np.asarray(a, dtype=float)), np.sort(np.asarray(b, dtype=float))
    tout = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, tout, side="right") / len(a)
    cdf_b = np.searchsorted(b, tout, side="right") / len(b)
    d = float(np.max(np.abs(cdf_a - cdf_b)))

    # p-valeur approchée (loi de Kolmogorov), formule classique
    n = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    if lam < 0.3:
        return d, 1.0  # écart trop petit pour être significatif
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, min(max(p, 0.0), 1.0)
