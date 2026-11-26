"""Le Model Registry de bout en bout, sur un MLflow local (SQLite) : aucun réseau."""

import importlib.util
from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("registre", ROOT / "ml/src/registry/registre.py")
registre = importlib.util.module_from_spec(spec)
spec.loader.exec_module(registre)


@pytest.fixture
def reg(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    mlflow.set_tracking_uri(uri)
    # artefacts dans tmp_path, pas dans le dossier du projet
    mlflow.set_experiment(
        experiment_id=mlflow.create_experiment(
            "exp-art", artifact_location=(tmp_path / "art").as_uri()
        )
    )
    return registre.Registre(registre.client_mlflow())


def cfg_test(tmp_path) -> dict:
    return {
        "nom": "ecotri-test",
        "experience": "exp-art",
        "run_name": "resnet18_ft",
        "artefact": "poids.pt",
        "fichier_local": str(tmp_path / "sortie" / "poids.pt"),
        "metrique": "val_f1_macro",
    }


def faux_entrainement(tmp_path, f1: float) -> str:
    poids = tmp_path / "poids.pt"
    poids.write_text(f"poids f1={f1}")
    with mlflow.start_run(run_name="resnet18_ft") as run:
        mlflow.log_metric("val_f1_macro", f1)
        mlflow.log_artifact(str(poids))
    return run.info.run_id


def test_cycle_complet(reg, tmp_path) -> None:
    cfg = cfg_test(tmp_path)

    faux_entrainement(tmp_path, 0.90)
    v1 = reg.enregistrer(cfg)
    assert reg.version_par_alias(cfg["nom"], "champion").version == v1.version  # premier = champion

    faux_entrainement(tmp_path, 0.85)  # moins bon
    reg.enregistrer(cfg)
    decision = reg.comparer(cfg, marge=0.0, promouvoir=True)
    assert decision["promu"] is False
    assert reg.version_par_alias(cfg["nom"], "champion").version == v1.version

    faux_entrainement(tmp_path, 0.93)  # meilleur
    v3 = reg.enregistrer(cfg)
    decision = reg.comparer(cfg, marge=0.0, promouvoir=True)
    assert decision["promu"] is True
    assert reg.version_par_alias(cfg["nom"], "champion").version == v3.version
    assert reg.version_par_alias(cfg["nom"], "precedent").version == v1.version

    info = reg.telecharger("cls", cfg)
    assert info["version"] == str(v3.version)
    assert Path(cfg["fichier_local"]).read_text() == "poids f1=0.93"

    reg.retour_arriere(cfg)
    assert reg.version_par_alias(cfg["nom"], "champion").version == v1.version


def test_meme_run_pas_de_doublon(reg, tmp_path) -> None:
    cfg = cfg_test(tmp_path)
    run_id = faux_entrainement(tmp_path, 0.90)
    a = reg.enregistrer(cfg, run_id)
    b = reg.enregistrer(cfg, run_id)
    assert a.version == b.version
