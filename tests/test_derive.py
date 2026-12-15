import numpy as np
from PIL import Image

from waste_core.derive import caracteristiques, comparer_ks


def test_caracteristiques_image_blanche():
    c = caracteristiques(Image.new("RGB", (50, 50), "white"))
    assert c["luminosite"] == 1.0
    assert c["contraste"] == 0.0


def test_meme_distribution_pas_de_derive():
    hasard = np.random.default_rng(0)
    _, p = comparer_ks(hasard.normal(0.5, 0.1, 200), hasard.normal(0.5, 0.1, 500))
    assert p > 0.05


def test_distribution_decalee_donne_une_derive():
    hasard = np.random.default_rng(0)
    d, p = comparer_ks(hasard.normal(0.2, 0.1, 100), hasard.normal(0.5, 0.1, 500))
    assert p < 0.01
    assert d > 0.5
