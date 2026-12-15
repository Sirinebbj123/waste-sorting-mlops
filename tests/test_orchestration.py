"""Vérifie la configuration de l'orchestration (sans installer Prefect)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def lire(chemin):
    return yaml.safe_load((ROOT / chemin).read_text(encoding="utf-8"))


def test_les_etapes_existent_dans_dvc_yaml():
    etapes_dvc = lire("dvc.yaml")["stages"]
    for etape in lire("ml/configs/orchestration.yaml")["etapes"]:
        assert etape in etapes_dvc, f"{etape} n'est pas dans dvc.yaml"


def test_les_timeouts_sont_positifs():
    for etape, minutes in lire("ml/configs/orchestration.yaml")["timeouts_minutes"].items():
        assert minutes > 0, etape


def test_le_registre_compare_sur_une_metrique():
    for cle, cfg in lire("ml/configs/registre.yaml")["modeles"].items():
        assert {"nom", "experience", "run_name", "artefact", "rapport", "metrique"} <= set(cfg), cle
