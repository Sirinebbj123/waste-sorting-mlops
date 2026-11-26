from fastapi.testclient import TestClient

from app.inference import get_pipeline
from app.main import app


class FauxPipeline:
    versions = {"detecteur": "yolo.pt (aaaa1111)", "classifieur": "cls.pt (bbbb2222)"}


def test_info() -> None:
    app.dependency_overrides[get_pipeline] = FauxPipeline
    try:
        reponse = TestClient(app).get("/info")
    finally:
        app.dependency_overrides.clear()

    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["versions"]["detecteur"] == "yolo.pt (aaaa1111)"
    assert set(corps["scores"]) == {"classifieur", "detecteur"}
    assert len(corps["classes"]) == 6
    assert {c["poubelle"] for c in corps["classes"]} == {"jaune", "verte", "grise"}


def test_info_affiche_le_registre(tmp_path, monkeypatch) -> None:
    from app.routers import info as module_info

    (tmp_path / "registre.json").write_text(
        '{"cls": {"nom": "ecotri-classifieur", "alias": "champion", "version": "3"}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(module_info, "RAPPORTS", tmp_path)
    app.dependency_overrides[get_pipeline] = FauxPipeline
    try:
        corps = TestClient(app).get("/info").json()
    finally:
        app.dependency_overrides.clear()
    assert corps["registre"]["cls"]["version"] == "3"
