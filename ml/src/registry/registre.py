"""Model Registry MLflow d'EcoTri : enregistrer, comparer, promouvoir, revenir en arrière.

Chaque entraînement devient une VERSION d'un modèle enregistré.
Des ALIAS disent le rôle de chaque version :
    champion   -> la version en service
    challenger -> la dernière version enregistrée, candidate
    precedent  -> l'ancien champion (pour revenir en arrière)

Utilisation (racine du projet, venv activé, variables MLFLOW_TRACKING_* définies) :
    python ml/src/registry/registre.py lister
    python ml/src/registry/registre.py enregistrer --modele cls
    python ml/src/registry/registre.py comparer --modele cls [--promouvoir]
    python ml/src/registry/registre.py promouvoir --modele cls --version 2
    python ml/src/registry/registre.py retour-arriere --modele cls
    python ml/src/registry/registre.py telecharger --modele cls
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from waste_core.promotion import est_meilleur  # noqa: E402

CONFIG = yaml.safe_load((ROOT / "ml" / "configs" / "registre.yaml").read_text(encoding="utf-8"))


def client_mlflow() -> MlflowClient:
    """Même règle que train_cls.py : DagsHub si MLFLOW_TRACKING_URI est défini, sinon mlflow.db."""
    uri = os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///" + (ROOT / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(uri)
    return MlflowClient()


# ---------- Les 3 seules fonctions qui touchent aux alias ----------


def lire_alias(client, nom, alias):
    """La version qui porte cet alias, ou None si personne ne le porte."""
    try:
        return client.get_model_version_by_alias(nom, alias)
    except MlflowException:
        return None


def poser_alias(client, nom, alias, version):
    client.set_registered_model_alias(nom, alias, str(version))
    print(f"  alias {alias} -> version {version}")


def retirer_alias(client, nom, alias):
    try:
        client.delete_registered_model_alias(nom, alias)
    except MlflowException:
        pass


# ---------- Outils ----------


def dernier_run(client, cfg):
    """Le dernier run terminé qui porte le bon nom dans la bonne expérience."""
    experience = client.get_experiment_by_name(cfg["experience"])
    if experience is None:
        raise SystemExit(f"Expérience MLflow introuvable : {cfg['experience']}")
    runs = client.search_runs(
        [experience.experiment_id],
        filter_string=f"attributes.run_name = '{cfg['run_name']}' "
        "and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise SystemExit(f"Aucun run terminé '{cfg['run_name']}' dans {cfg['experience']}")
    return runs[0]


def score_du_run(run_id, cfg):
    """Score lu dans le rapport JSON du run : c'est celui du MEILLEUR modèle gardé.

    (La métrique affichée par MLflow est celle de la dernière époque, pas forcément la meilleure.)
    """
    with tempfile.TemporaryDirectory() as dossier:
        chemin = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=cfg["rapport"], dst_path=dossier
        )
        rapport = json.loads(Path(chemin).read_text(encoding="utf-8"))
    return float(rapport[cfg["metrique"]])

def score_version(client, cfg, version):
    """Score d'une version (tag 'score'). S'il manque (version créée avant ce script),
    on le lit dans le rapport JSON de son run et on l'ajoute à la version."""
    if version is None:
        return None
    if "score" not in version.tags:
        score = score_du_run(version.run_id, cfg)
        client.set_model_version_tag(cfg["nom"], version.version, "score", str(score))
        print(f"  (score ajouté à la version {version.version} : {score})")
        return score
    return float(version.tags["score"])


# ---------- Les commandes ----------


def enregistrer(client, cfg, run_id=None):
    """Crée une nouvelle version à partir d'un run. Elle devient challenger
    (ou champion directement si le modèle n'a pas encore de champion)."""
    nom = cfg["nom"]
    run = client.get_run(run_id) if run_id else dernier_run(client, cfg)
    rid = run.info.run_id

    try:
        client.create_registered_model(nom, description=f"EcoTri, comparé sur {cfg['metrique']}")
        print(f"Modèle créé dans le registre : {nom}")
    except MlflowException:
        pass  # il existe déjà

    for v in client.search_model_versions(f"name='{nom}'"):
        if v.run_id == rid:
            print(f"Le run {rid[:8]} est déjà la version {v.version} de {nom} : rien à faire")
            return v

    score = score_du_run(rid, cfg)
    version = client.create_model_version(
        nom,
        source=f"{run.info.artifact_uri}/{cfg['artefact']}",
        run_id=rid,
        tags={
            "score": str(score),
            "metrique": cfg["metrique"],
            "git_commit": run.data.tags.get("git_commit", "inconnu"),
            "data_version": run.data.tags.get("data_version", "inconnue"),
        },
    )
    print(f"{nom} version {version.version} créée (run {rid[:8]}, {cfg['metrique']}={score})")

    if lire_alias(client, nom, "champion") is None:
        poser_alias(client, nom, "champion", version.version)
    else:
        poser_alias(client, nom, "challenger", version.version)
    return version


def promouvoir(client, cfg, version):
    """La version devient champion ; l'ancien champion devient precedent."""
    nom = cfg["nom"]
    ancien = lire_alias(client, nom, "champion")
    if ancien is not None and str(ancien.version) == str(version):
        print(f"La version {version} est déjà champion")
        return
    if ancien is not None:
        poser_alias(client, nom, "precedent", ancien.version)
    poser_alias(client, nom, "champion", version)
    challenger = lire_alias(client, nom, "challenger")
    if challenger is not None and str(challenger.version) == str(version):
        retirer_alias(client, nom, "challenger")


def comparer(client, cfg, avec_promotion=False):
    """Compare challenger et champion. Promeut seulement si --promouvoir ET meilleur.
    Renvoie True si le challenger est meilleur."""
    nom = cfg["nom"]
    champion = lire_alias(client, nom, "champion")
    challenger = lire_alias(client, nom, "challenger")
    if challenger is None:
        print(f"{nom} : pas de challenger à comparer")
        return False

    s_champion = score_version(client, cfg, champion)
    s_challenger = score_version(client, cfg, challenger)
    meilleur = est_meilleur(s_challenger, s_champion, CONFIG["marge_promotion"])
    print(f"{nom} ({cfg['metrique']})")
    print(f"  champion   v{champion.version if champion else '-'} : {s_champion}")
    print(f"  challenger v{challenger.version} : {s_challenger}")
    print("  => challenger MEILLEUR" if meilleur else "  => challenger PAS meilleur : on garde le champion")

    if meilleur and avec_promotion:
        promouvoir(client, cfg, challenger.version)
    return meilleur


def retour_arriere(client, cfg):
    """Rollback : precedent redevient champion (et inversement)."""
    nom = cfg["nom"]
    champion = lire_alias(client, nom, "champion")
    precedent = lire_alias(client, nom, "precedent")
    if precedent is None:
        raise SystemExit(f"{nom} : pas de version 'precedent', retour arrière impossible")
    poser_alias(client, nom, "champion", precedent.version)
    poser_alias(client, nom, "precedent", champion.version)


def telecharger(client, cfg):
    """Copie les poids du champion dans ml/models/ (là où l'API les cherche)."""
    nom = cfg["nom"]
    champion = lire_alias(client, nom, "champion")
    if champion is None:
        raise SystemExit(f"{nom} : pas de champion")
    destination = ROOT / "ml" / "models" / cfg.get("fichier_local", cfg["artefact"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as dossier:
        chemin = mlflow.artifacts.download_artifacts(
            run_id=champion.run_id, artifact_path=cfg["artefact"], dst_path=dossier
        )
        shutil.copy2(chemin, destination)
    print(f"{nom} v{champion.version} (champion) -> {destination.relative_to(ROOT)}")


def lister(client):
    for cle, cfg in CONFIG["modeles"].items():
        nom = cfg["nom"]
        try:
            alias_par_version = {}
            for alias, v in client.get_registered_model(nom).aliases.items():
                alias_par_version.setdefault(str(v), []).append(alias)
        except MlflowException:
            print(f"{cle:5} {nom} : pas encore enregistré")
            continue
        print(f"{cle:5} {nom}")
        versions = client.search_model_versions(f"name='{nom}'")
        for v in sorted(versions, key=lambda v: int(v.version)):
            alias = ", ".join(alias_par_version.get(str(v.version), []))
            print(f"   v{v.version:<3} {cfg['metrique']}={v.tags.get('score')}  "
                  f"run {v.run_id[:8]}  {alias}")


def main():
    parser = argparse.ArgumentParser(description="Model Registry MLflow d'EcoTri")
    parser.add_argument(
        "commande",
        choices=["lister", "enregistrer", "comparer", "promouvoir", "retour-arriere", "telecharger"],
    )
    parser.add_argument("--modele", choices=list(CONFIG["modeles"]), default="cls")
    parser.add_argument("--run-id", help="enregistrer un run précis (sinon : le dernier)")
    parser.add_argument("--version", help="version à promouvoir")
    parser.add_argument("--promouvoir", action="store_true", help="avec comparer")
    args = parser.parse_args()

    client = client_mlflow()
    cfg = CONFIG["modeles"][args.modele]
    if args.commande == "lister":
        lister(client)
    elif args.commande == "enregistrer":
        enregistrer(client, cfg, args.run_id)
    elif args.commande == "comparer":
        comparer(client, cfg, args.promouvoir)
    elif args.commande == "promouvoir":
        if not args.version:
            raise SystemExit("Indique la version : --version 2")
        promouvoir(client, cfg, args.version)
    elif args.commande == "retour-arriere":
        retour_arriere(client, cfg)
    elif args.commande == "telecharger":
        telecharger(client, cfg)


if __name__ == "__main__":
    main()