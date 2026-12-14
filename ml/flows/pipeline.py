"""Flow Prefect ecotri-pipeline : dvc pull -> étapes DVC -> dvc push.

    python ml/flows/pipeline.py                                  # run normal
    python ml/flows/pipeline.py --pannes 2                       # dvc pull échoue 2 fois puis réussit
    python ml/flows/pipeline.py --echec train_cls                # échec définitif + repli
    python ml/flows/pipeline.py --etapes train_cls --forcer --sans-pull   # réentraîner train_cls
"""

import argparse

from prefect import flow
from taches import CONFIG, dvc_reseau, etape_dvc, flow_echoue, repli


@flow(name="ecotri-pipeline", on_failure=[flow_echoue], log_prints=True)
def pipeline(
    etapes: list[str] | None = None,
    forcer: bool = False,
    sans_pull: bool = False,
    pannes: int = 0,
    echec: str = "",
) -> None:
    etapes = etapes or CONFIG["etapes"]

    if not sans_pull:
        dvc_reseau("pull", pannes_simulees=pannes)

    for etape in etapes:
        # return_state=True : on récupère l'état au lieu de planter tout de suite
        etat = etape_dvc(etape, forcer=forcer, echec_simule=(etape == echec), return_state=True)
        if etat.is_failed():
            repli(etape)
            raise RuntimeError(f"Étape {etape} en échec : état stable remis, champion inchangé")

    if not sans_pull:
        dvc_reseau("push")
    print(f"Pipeline terminé : {', '.join(etapes)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--etapes", nargs="+", help="par défaut : celles de orchestration.yaml")
    p.add_argument("--forcer", action="store_true", help="relancer même si DVC dit à jour")
    p.add_argument("--sans-pull", action="store_true", help="ni dvc pull ni dvc push")
    p.add_argument("--pannes", type=int, default=0, help="simuler N pannes réseau")
    p.add_argument("--echec", default="", help="simuler l'échec de cette étape")
    a = p.parse_args()
    pipeline(etapes=a.etapes, forcer=a.forcer, sans_pull=a.sans_pull, pannes=a.pannes, echec=a.echec)