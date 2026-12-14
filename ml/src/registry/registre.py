"""Model Registry MLflow (sur DagsHub) : enregistrer, comparer, promouvoir et récupérer les modèles.

Deux modèles enregistrés : ecotri-classifieur (ResNet18) et ecotri-detecteur (YOLOv8n).
Chaque entraînement devient une *version* ; des *alias* disent quel est son rôle :
    champion   -> modèle en service (mis dans l'image Docker par le CD)
    challenger -> dernier modèle enregistré, candidat
    precedent  -> ancien champion (retour arrière)

Utilisation (racine du projet, venv activé, variables MLFLOW_TRACKING_* définies) :
    python ml/src/registry/registre.py lister
    python ml/src/registry/registre.py enregistrer --modele cls           # dernier run resnet18_ft
    python ml/src/registry/registre.py enregistrer --modele cls --run-id <id>
    python ml/src/registry/registre.py comparer --modele cls              # challenger contre champion
    python ml/src/registry/registre.py comparer --modele cls --promouvoir # promeut seulement si meilleur
    python ml/src/registry/registre.py promouvoir --modele cls --version 3
    python ml/src/registry/registre.py retour-arriere --modele cls        # champion <- precedent
    python ml/src/registry/registre.py telecharger --modele tous          # poids du champion -> ml/models/
    python ml/src/registry/registre.py resume                             # ce qui a été téléchargé

Lit : ml/configs/registre.yaml
Écrit (telecharger) : ml/models/*.pt et ml/reports/registre.json (versions en service, lu par /info)

Si le serveur MLflow ne connaît pas les alias (vieux serveur), le script se replie sur les
anciens « stages » : champion = Production, challenger = Staging, precedent = Archived.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from waste_core.promotion import decider_promotion  # noqa: E402

CONFIG = ROOT / "ml" / "configs" / "registre.yaml"
RAPPORT_REGISTRE = ROOT / "ml" / "reports" / "registre.json"
STAGES = {"champion": "Production", "challenger": "Staging", "precedent": "Archived"}


def lire_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def client_mlflow() -> MlflowClient:
    uri = os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///" + (ROOT / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(uri)
    return MlflowClient()


def commit_git() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "inconnu"


class Registre:
    """Petite surcouche du MlflowClient : alias, avec repli sur les stages si besoin."""

    def __init__(self, client: MlflowClient | None = None):
        self.client = client or client_mlflow()
        self.avec_alias = True

    # ---------- alias / stages ----------

    def poser_alias(self, nom: str, alias: str, version: str) -> None:
        if self.avec_alias:
            try:
                self.client.set_registered_model_alias(nom, alias, str(version))
                return
            except MlflowException as erreur:
                print(f"[registre] alias refusés par le serveur ({erreur.error_code}) : stages")
                self.avec_alias = False
        self.client.transition_model_version_stage(nom, str(version), STAGES[alias])

    def retirer_alias(self, nom: str, alias: str) -> None:
        if self.avec_alias:
            try:
                self.client.delete_registered_model_alias(nom, alias)
            except MlflowException:
                pass

    def version_par_alias(self, nom: str, alias: str):
        """La version qui porte cet alias, ou None."""
        if self.avec_alias:
            try:
                return self.client.get_model_version_by_alias(nom, alias)
            except MlflowException as erreur:
                if erreur.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
                    return None  # modèle ou alias pas encore créé
                print(f"[registre] alias non lus par le serveur ({erreur.error_code}) : stages")
                self.avec_alias = False
        versions = [
            v for v in self.client.search_model_versions(f"name='{nom}'")
            if v.current_stage == STAGES[alias]
        ]
        return max(versions, key=lambda v: int(v.version)) if versions else None

    def _modele_existe(self, nom: str) -> bool:
        try:
            self.client.get_registered_model(nom)
            return True
        except MlflowException:
            return False

    # ---------- actions ----------

    def dernier_run(self, cfg: dict, run_id: str | None = None):
        if run_id:
            return self.client.get_run(run_id)
        experience = self.client.get_experiment_by_name(cfg["experience"])
        if experience is None:
            raise SystemExit(f"Expérience MLflow introuvable : {cfg['experience']}")
        runs = self.client.search_runs(
            [experience.experiment_id],
            filter_string=f"attributes.run_name = '{cfg['run_name']}' "
            "and attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if not runs:
            raise SystemExit(f"Aucun run terminé « {cfg['run_name']} » dans {cfg['experience']}")
        return runs[0]

    def enregistrer(self, cfg: dict, run_id: str | None = None, alias: str = "challenger"):
        """Crée une version du modèle à partir d'un run (ou réutilise celle qui existe déjà)."""
        nom = cfg["nom"]
        run = self.dernier_run(cfg, run_id)
        rid = run.info.run_id
        fichiers = {a.path for a in self.client.list_artifacts(rid)}
        if cfg["artefact"] not in fichiers:
            raise SystemExit(f"Le run {rid} ne contient pas {cfg['artefact']} (trouvé : {fichiers})")

        if not self._modele_existe(nom):
            self.client.create_registered_model(
                nom,
                tags={"projet": "ecotri", "metrique": cfg["metrique"]},
                description=f"EcoTri · {cfg['run_name']} (comparé sur {cfg['metrique']})",
            )
            print(f"[registre] modèle créé : {nom}")

        deja = [v for v in self.client.search_model_versions(f"name='{nom}'") if v.run_id == rid]
        if deja:  # rien de nouveau : on ne touche pas aux alias
            version = deja[0]
            print(f"[registre] le run {rid[:8]} est déjà la version {version.version} de {nom}")
            return version
        else:
            score = self.score_du_run(run, cfg)
            version = self.client.create_model_version(
                nom,
                source=f"{run.info.artifact_uri}/{cfg['artefact']}",
                run_id=rid,
                tags={
                    "artefact": cfg["artefact"],
                    "metrique": cfg["metrique"],
                    cfg["metrique"]: "" if score is None else str(score),
                    "git_commit": run.data.tags.get("git_commit", commit_git()),
                    "data_version": run.data.tags.get("data_version", "inconnue"),
                },
                description=f"run {run.info.run_name} ({rid[:8]}), {cfg['metrique']}={score}",
            )
            print(f"[registre] {nom} version {version.version} créée depuis le run {rid[:8]}")

        if self.version_par_alias(nom, "champion") is None:
            # premier modèle du registre : il devient directement champion
            self.poser_alias(nom, "champion", version.version)
            print(f"[registre] aucun champion : version {version.version} -> champion")
        else:
            self.poser_alias(nom, alias, version.version)
            print(f"[registre] version {version.version} -> {alias}")
        return version

    def score_du_run(self, run, cfg: dict) -> float | None:
        """Score du mod?le gard? (rapport JSON du run), pas celui de la derni?re ?poque."""
        nom = Path(cfg.get("rapport", "")).name
        if nom:
            try:
                with tempfile.TemporaryDirectory() as dossier:
                    chemin = mlflow.artifacts.download_artifacts(
                        run_id=run.info.run_id, artifact_path=nom, dst_path=dossier
                    )
                    rapport = json.loads(Path(chemin).read_text(encoding="utf-8"))
                if cfg["metrique"] in rapport:
                    return float(rapport[cfg["metrique"]])
            except Exception:
                pass
        return run.data.metrics.get(cfg["metrique"])

    def score(self, cfg: dict, version) -> float | None:
        if version is None:
            return None
        valeur = (version.tags or {}).get(cfg["metrique"])
        if valeur not in (None, ""):
            return float(valeur)
        return self.client.get_run(version.run_id).data.metrics.get(cfg["metrique"])

    def promouvoir(self, cfg: dict, version: str, raison: str = "promotion manuelle") -> None:
        nom = cfg["nom"]
        ancien = self.version_par_alias(nom, "champion")
        if ancien is not None and str(ancien.version) == str(version):
            print(f"[registre] la version {version} est déjà champion")
            return
        if ancien is not None:
            self.poser_alias(nom, "precedent", ancien.version)
        self.poser_alias(nom, "champion", version)
        challenger = self.version_par_alias(nom, "challenger")
        if challenger is not None and str(challenger.version) == str(version):
            self.retirer_alias(nom, "challenger")
        quand = datetime.now(UTC).isoformat(timespec="seconds")
        self.client.set_model_version_tag(nom, str(version), "promu_le", quand)
        self.client.set_model_version_tag(nom, str(version), "raison_promotion", raison)
        avant = ancien.version if ancien is not None else "aucun"
        print(f"[registre] {nom} : champion v{avant} -> v{version} ({raison})")

    def comparer(self, cfg: dict, marge: float, promouvoir: bool = False) -> dict:
        nom = cfg["nom"]
        champion = self.version_par_alias(nom, "champion")
        challenger = self.version_par_alias(nom, "challenger")
        decision = decider_promotion(self.score(cfg, champion), self.score(cfg, challenger), marge)
        resultat = {
            "modele": nom,
            "metrique": cfg["metrique"],
            "champion": None if champion is None else champion.version,
            "score_champion": self.score(cfg, champion),
            "challenger": None if challenger is None else challenger.version,
            "score_challenger": self.score(cfg, challenger),
            **decision,
            "promu": False,
        }
        if challenger is None:
            resultat["raison"] = "pas de challenger à comparer"
            resultat["promouvoir"] = False
        elif promouvoir and decision["promouvoir"]:
            self.promouvoir(cfg, challenger.version, raison=decision["raison"])
            resultat["promu"] = True
        print(json.dumps(resultat, indent=2, ensure_ascii=False))
        return resultat

    def retour_arriere(self, cfg: dict) -> None:
        precedent = self.version_par_alias(cfg["nom"], "precedent")
        if precedent is None:
            raise SystemExit("Pas de version « precedent » : rien à restaurer")
        self.promouvoir(cfg, precedent.version, raison="retour arrière")

    def telecharger(self, cle: str, cfg: dict, alias: str = "champion") -> dict:
        """Copie les poids de la version `alias` à l'endroit attendu par l'API (ml/models/...)."""
        version = self.version_par_alias(cfg["nom"], alias)
        if version is None:
            raise SystemExit(f"{cfg['nom']} n'a pas de version « {alias} »")
        artefact = (version.tags or {}).get("artefact", cfg["artefact"])
        with tempfile.TemporaryDirectory() as dossier:
            chemin = mlflow.artifacts.download_artifacts(
                run_id=version.run_id, artifact_path=artefact, dst_path=dossier
            )
            cible = ROOT / cfg["fichier_local"]
            cible.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(chemin, cible)
        info = {
            "nom": cfg["nom"],
            "alias": alias,
            "version": str(version.version),
            "run_id": version.run_id,
            cfg["metrique"]: self.score(cfg, version),
        }
        print(f"[registre] {cfg['nom']} v{version.version} ({alias}) -> {cfg['fichier_local']}")
        return info

    def lister(self, config: dict) -> None:
        for cle, cfg in config["modeles"].items():
            nom = cfg["nom"]
            if not self._modele_existe(nom):
                print(f"{cle:5s} {nom} : pas encore enregistré")
                continue
            roles = {}
            for alias in STAGES:
                v = self.version_par_alias(nom, alias)
                if v is not None:
                    roles.setdefault(str(v.version), []).append(alias)
            print(f"{cle:5s} {nom}")
            for v in sorted(
                self.client.search_model_versions(f"name='{nom}'"), key=lambda v: int(v.version)
            ):
                score = self.score(cfg, v)
                texte = "-" if score is None else f"{score:.4f}"
                etiquettes = ", ".join(roles.get(str(v.version), []))
                print(f"   v{v.version:<3} {cfg['metrique']}={texte:7s} run {v.run_id[:8]}  {etiquettes}")


def ecrire_rapport(infos: dict) -> None:
    """ml/reports/registre.json : versions du registre mises dans l'image (affichées par /info)."""
    ancien = {}
    if RAPPORT_REGISTRE.exists():
        ancien = json.loads(RAPPORT_REGISTRE.read_text(encoding="utf-8"))
    ancien.update(infos)
    RAPPORT_REGISTRE.parent.mkdir(parents=True, exist_ok=True)
    RAPPORT_REGISTRE.write_text(json.dumps(ancien, indent=2, ensure_ascii=False), encoding="utf-8")


def resume_markdown() -> str:
    if not RAPPORT_REGISTRE.exists():
        return "Aucun modèle du registre dans cette image (modèles DVC)."
    infos = json.loads(RAPPORT_REGISTRE.read_text(encoding="utf-8"))
    lignes = ["### Modèles déployés (Model Registry MLflow)", "",
              "| Modèle | Version | Alias | Run |", "|---|---|---|---|"]
    for info in infos.values():
        lignes.append(f"| {info['nom']} | v{info['version']} | {info['alias']} | "
                      f"`{info['run_id'][:8]}` |")
    return "\n".join(lignes)


def main() -> None:
    config = lire_config()
    choix = list(config["modeles"])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sous = parser.add_subparsers(dest="action", required=True)
    sous.add_parser("lister")
    sous.add_parser("resume", help="tableau Markdown de ml/reports/registre.json (pour le CD)")
    p = sous.add_parser("enregistrer")
    p.add_argument("--modele", choices=choix, required=True)
    p.add_argument("--run-id")
    p = sous.add_parser("comparer")
    p.add_argument("--modele", choices=choix, required=True)
    p.add_argument("--marge", type=float, default=config.get("marge_promotion", 0.0))
    p.add_argument("--promouvoir", action="store_true", help="promeut si le challenger est meilleur")
    p = sous.add_parser("promouvoir")
    p.add_argument("--modele", choices=choix, required=True)
    p.add_argument("--version", required=True)
    p = sous.add_parser("retour-arriere")
    p.add_argument("--modele", choices=choix, required=True)
    p = sous.add_parser("telecharger")
    p.add_argument("--modele", choices=[*choix, "tous"], default="tous")
    p.add_argument("--alias", default="champion")
    args = parser.parse_args()

    if args.action == "resume":
        print(resume_markdown())
        return
    registre = Registre()
    if args.action == "lister":
        registre.lister(config)
        return
    if args.action == "telecharger":
        if args.modele != "tous":
            ecrire_rapport({args.modele: registre.telecharger(
                args.modele, config["modeles"][args.modele], args.alias)})
            return
        infos = {}
        for cle in choix:  # un modèle absent du registre garde sa version DVC
            try:
                infos[cle] = registre.telecharger(cle, config["modeles"][cle], args.alias)
            except SystemExit as erreur:
                print(f"[registre] {cle} ignoré : {erreur}")
        if not infos:
            raise SystemExit("Aucun modèle téléchargé depuis le registre")
        ecrire_rapport(infos)
        return
    cfg = config["modeles"][args.modele]
    if args.action == "enregistrer":
        registre.enregistrer(cfg, args.run_id)
    elif args.action == "comparer":
        registre.comparer(cfg, args.marge, args.promouvoir)
    elif args.action == "promouvoir":
        registre.promouvoir(cfg, args.version)
    elif args.action == "retour-arriere":
        registre.retour_arriere(cfg)


if __name__ == "__main__":
    main()
