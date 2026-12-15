"""Surveillance du modèle : avis des utilisateurs (qualité) et dérive des données."""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.derive import etat_derive
from app.metrics import AVIS

router = APIRouter()


class Avis(BaseModel):
    correct: bool = Field(description="true si la prédiction était juste")
    matiere: str = Field(default="aucune", examples=["plastic"])


@router.post("/feedback")
def feedback(avis: Avis) -> dict[str, str]:
    """Bouton « correct » / « prédiction fausse » de la page web."""
    AVIS.labels(correct="oui" if avis.correct else "non", matiere=avis.matiere).inc()
    return {"statut": "merci"}


@router.get("/derive")
def derive() -> dict:
    """Les photos récentes ressemblent-elles aux photos d'entraînement ? (test KS)"""
    return etat_derive()
