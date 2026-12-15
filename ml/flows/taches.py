"""Tâches Prefect d'EcoTri.

Gestion des erreurs :
- erreur RÉSEAU (DagsHub injoignable) : passagère -> on réessaie (retries + retry_delay_seconds) ;
- autre erreur (bug, données manquantes) : définitive -> on ne réessaie pas (retry_condition_fn) ;
- étape trop longue : arrêtée au bout du timeout ;
- chaque échec est noté par un hook on_failure dans ml/reports/orchestration/journal.jsonl ;
- si une étape DVC échoue, la tâche de repli remet les fichiers dans l'état de dvc.lock.
"""

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import yaml
from prefect import get_run_logger, task
from prefect.runtime import task_run

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "ml" / "configs" / "orchestration.yaml").read_text(encoding="utf-8"))
JOURNAL = ROOT / "ml" / "reports" / "orchestration" / "journal.jsonl"
MOTS_RESEAU = ("connection", "timed out", "temporarily", "ssl", "502", "503", "504")


class ErreurReseau(RuntimeError):
    """Erreur passagère : ça vaut la peine de réessayer."""


# ---------- Hooks ----------


def noter(evenement: dict) -> None:
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    evenement = {"quand": datetime.now().isoformat(timespec="seconds"), **evenement}
    with JOURNAL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(evenement, ensure_ascii=False) + "\n")


def tache_echouee(tache, run, etat) -> None:
    """Hook on_failure d'une tâche : appelé une fois, quand toutes les tentatives ont échoué."""
    noter({"type": "tache", "nom": run.name, "tentatives": run.run_count, "message": etat.message})


def flow_echoue(flow, run, etat) -> None:
    """Hook on_failure d'un flow."""
    noter({"type": "flow", "nom": f"{flow.name}/{run.name}", "message": etat.message})


def seulement_erreur_reseau(tache, run, etat) -> bool:
    """retry_condition_fn : True = on réessaie. On ne réessaie que les ErreurReseau."""
    try:
        etat.result()
    except ErreurReseau:
        return True
    except Exception:
        return False
    return False


# ---------- Lancer une commande ----------


def lancer(commande: list[str], timeout_s: int) -> str:
    """Lance une commande dans le dossier du projet, avec un délai maximum."""
    logger = get_run_logger()
    logger.info("$ %s", " ".join(commande))
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    processus = subprocess.Popen(
        commande, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env,
    )
    try:
        sortie, _ = processus.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        # Arrêter la commande ET ses enfants (dvc lance python train_cls.py)
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(processus.pid)], capture_output=True)
        else:
            processus.kill()
        processus.communicate()
        raise TimeoutError(f"délai dépassé ({timeout_s} s) : {' '.join(commande)}") from None

    for ligne in sortie.strip().splitlines()[-20:]:
        logger.info(ligne)
    if processus.returncode != 0:
        if any(mot in sortie.lower() for mot in MOTS_RESEAU):
            raise ErreurReseau(f"code {processus.returncode}, problème réseau : {' '.join(commande)}")
        raise RuntimeError(f"code {processus.returncode} : {' '.join(commande)}")
    return sortie


def timeout_etape(etape: str) -> int:
    minutes = CONFIG["timeouts_minutes"]
    return 60 * minutes.get(etape, minutes["defaut"])


# ---------- Les tâches ----------


@task(
    task_run_name="dvc {action}",
    retries=CONFIG["reseau"]["tentatives"],
    retry_delay_seconds=CONFIG["reseau"]["attentes_secondes"],
    retry_condition_fn=seulement_erreur_reseau,
    timeout_seconds=1800,
    on_failure=[tache_echouee],
)
def dvc_reseau(action: str, pannes_simulees: int = 0) -> None:
    """dvc pull ou dvc push (DagsHub). pannes_simulees=2 : les 2 premiers essais échouent."""
    if task_run.run_count <= pannes_simulees:
        raise ErreurReseau(f"panne réseau simulée (essai {task_run.run_count})")
    lancer(["dvc", action], timeout_s=1800)


@task(task_run_name="dvc repro {etape}", on_failure=[tache_echouee])
def etape_dvc(etape: str, forcer: bool = False, echec_simule: bool = False) -> None:
    """Une étape de dvc.yaml. Pas de nouvel essai : une erreur de code reviendrait à chaque fois."""
    if echec_simule:
        raise RuntimeError(f"échec simulé de l'étape {etape}")
    commande = ["dvc", "repro", "--single-item", etape]
    if forcer:
        commande.append("--force")
    lancer(commande, timeout_s=timeout_etape(etape))


@task(task_run_name="repli après {etape}")
def repli(etape: str) -> None:
    """Remet les sorties de l'étape comme dans dvc.lock (le dernier état qui marchait).
    Le registre n'a pas été touché : le champion reste en service."""
    lancer(["dvc", "checkout", "--force", etape], timeout_s=600)