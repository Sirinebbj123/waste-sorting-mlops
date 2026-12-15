"""Tests de /feedback, /derive et des métriques de ressources."""

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.main import app


def valeur(nom: str, **etiquettes: str) -> float:
    return REGISTRY.get_sample_value(nom, etiquettes) or 0.0


def test_feedback_compte_les_predictions_fausses():
    avant = valeur("ecotri_avis_total", correct="non", matiere="glass")
    reponse = TestClient(app).post("/feedback", json={"correct": False, "matiere": "glass"})

    assert reponse.status_code == 200
    assert valeur("ecotri_avis_total", correct="non", matiere="glass") == avant + 1


def test_derive_repond_meme_sans_photos():
    reponse = TestClient(app).get("/derive")

    assert reponse.status_code == 200
    assert reponse.json()["derive"] is False


def test_metrics_contient_le_disque():
    texte = TestClient(app).get("/metrics").text

    assert "ecotri_disque_libre_octets" in texte
