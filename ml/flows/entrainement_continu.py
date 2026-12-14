"""Flow Prefect ecotri-entrainement-continu (CT) pour le classifieur.

1. Faut-il réentraîner ? (DVC voit de nouvelles données / un code modifié, ou --simuler-derive)
2. Réentraîner train_cls (dvc repro)
3. Enregistrer le nouveau modèle comme challenger dans le Model Registry
4. Le comparer au champion : promu seulement s'il est meilleur
5. Sinon : remettre l'ancien modèle en local (le champion reste en service)

    python ml/flows/entrainement_continu.py                   # décide tout seul
    python ml/flows/entrainement_continu.py --simuler-derive  # force le réentraînement (~20 min)
"""

import argparse
import sys

from prefect import flow, task
from prefect.artifacts import create_markdown_artifact
from taches import ROOT, etape_dvc, flow_echoue, lancer, repli, tache_echouee

sys.path.insert(0, str(ROOT / "ml" / "src" / "registry"))
import registre  # noqa: E402  (le script de Syrine)

CFG = registre.CONFIG["modeles"]["cls"]


@task(name="faut-il réentraîner ?")
def raison_de_reentrainer(simuler_derive: bool) -> str | None:
    if simuler_derive:
        return "dérive simulée"
    sortie = lancer(["dvc", "status", "train_cls"], timeout_s=300)
    if "up to date" not in sortie:
        return "nouvelles données ou code modifié (dvc status)"
    return None


@task(name="enregistrer le challenger", retries=2, retry_delay_seconds=30, on_failure=[tache_echouee])
def enregistrer_challenger() -> str:
    client = registre.client_mlflow()
    return str(registre.enregistrer(client, CFG).version)


@task(name="comparer au champion", retries=2, retry_delay_seconds=30, on_failure=[tache_echouee])
def comparer_et_promouvoir() -> bool:
    client = registre.client_mlflow()
    return registre.comparer(client, CFG, avec_promotion=True)


@task(name="garder l'ancien modèle")
def garder_ancien_modele() -> None:
    """Le challenger est refusé : on remet dvc.lock, les rapports et les poids d'avant."""
    lancer(["git", "checkout", "--", "dvc.lock", "ml/reports"], timeout_s=60)
    lancer(["dvc", "checkout", "--force", "train_cls"], timeout_s=600)


@flow(name="ecotri-entrainement-continu", on_failure=[flow_echoue], log_prints=True)
def entrainement_continu(simuler_derive: bool = False) -> str:
    raison = raison_de_reentrainer(simuler_derive)
    if raison is None:
        decision = "rien à faire : pas de nouvelles données"
    else:
        print(f"Réentraînement : {raison}")
        etat = etape_dvc("train_cls", forcer=True, return_state=True)
        if etat.is_failed():
            repli("train_cls")
            raise RuntimeError("Réentraînement en échec : état stable remis, champion inchangé")
        version = enregistrer_challenger()
        if comparer_et_promouvoir():
            decision = f"version {version} PROMUE champion"
        else:
            garder_ancien_modele()
            decision = f"version {version} REFUSÉE (pas meilleure) : le champion reste"

    create_markdown_artifact(
        key="ecotri-decision-ct",
        markdown=f"| Déclencheur | Décision |\n|---|---|\n| {raison or 'aucun'} | {decision} |",
        description="Décision de l'entraînement continu",
    )
    print(decision)
    return decision


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simuler-derive", action="store_true")
    entrainement_continu(simuler_derive=p.parse_args().simuler_derive)