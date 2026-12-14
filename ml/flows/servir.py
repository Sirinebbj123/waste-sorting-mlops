"""Rend les flows lançables depuis l'interface Prefect (onglet Deployments) et les planifie.
Laisser la fenêtre ouverte : python ml/flows/servir.py
"""

from entrainement_continu import entrainement_continu
from pipeline import pipeline
from prefect import serve

if __name__ == "__main__":
    serve(
        pipeline.to_deployment(name="manuel"),
        entrainement_continu.to_deployment(name="hebdomadaire", cron="0 3 * * 1"),  # lundi 3 h
    )