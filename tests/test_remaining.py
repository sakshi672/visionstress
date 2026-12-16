import io
import stat
import zipfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from visionstress.service.api import create_app
from visionstress.service.db import Base, make_engine, make_session_factory
from visionstress.service.inference import InferenceSettings
from visionstress.service.tables import Dataset, Project, RegisteredModel
from visionstress.service.yolo_data import validate_yolo_dataset
from visionstress.service.tables import Job
from visionstress.service.storage import LocalArtifactStore


def client_for(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIONSTRESS_TESTING", "1")
    engine = make_engine(f"sqlite:///{tmp_path / 'test.sqlite3'}")
    Base.metadata.create_all(engine)
    sessions = make_session_factory(engine)
    client = TestClient(create_app(sessions, tmp_path / "data", tmp_path / "models", tmp_path / "outputs"))
    return client, sessions, engine


def archive(entries):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for name, data in entries.items():
            zipped.writestr(name, data)
    return output.getvalue()


def tiny_zip():
    image = np.full((40, 50, 3), 80, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return {"classes.json": b'["object"]', "images/a.jpg": encoded.tobytes(), "labels/a.txt": b"0 0.5 0.5 0.4 0.4\n"}


def test_project_edit_and_delete_keep_job_evidence(tmp_path, monkeypatch):
    client, sessions, engine = client_for(tmp_path, monkeypatch)
    project_id = client.post("/api/projects", json={"name": "Before"}).json()["id"]
    updated = client.patch(f"/api/projects/{project_id}", json={"name": "After", "description": "Description"})
    assert updated.status_code == 200
    assert updated.json()["name"] == "After"
    with sessions.begin() as db:
        db.add(Dataset(id=1, project_id=project_id, name="D", root="unused", digest="hash", manifest={}))
        db.add(RegisteredModel(id=1, project_id=project_id, name="M", path="unused", digest="hash", provenance="test", classes=[]))
        db.add(Job(project_id=project_id, dataset_id=1, model_id=1, status="queued", spec={}, progress=0))
    assert client.delete(f"/api/projects/{project_id}").status_code == 409
    empty_id = client.post("/api/projects", json={"name": "Empty"}).json()["id"]
    assert client.delete(f"/api/projects/{empty_id}").status_code == 204
    assert all(item["id"] != empty_id for item in client.get("/api/projects").json())
    engine.dispose()


def test_auth_protects_api_and_uses_httponly_session(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIONSTRESS_API_TOKEN", "a" * 32)
    client, _, engine = client_for(tmp_path, monkeypatch)
    assert client.get("/api/session").json() == {"required": True, "authenticated": False}
    assert client.get("/api/projects").status_code == 401
    assert client.post("/api/session", json={"token": "wrong"}).status_code == 401
    response = client.post("/api/session", json={"token": "a" * 32})
    assert response.status_code == 200
    assert "httponly" in response.headers["set-cookie"].lower()
    assert client.get("/api/projects").status_code == 200
    assert client.post("/api/projects", json={"name": "bad"}, headers={"origin": "http://evil.example"}).status_code == 403
    assert client.delete("/api/session").status_code == 200
    assert client.get("/api/projects").status_code == 401
    assert client.get("/api/projects", headers={"Authorization": "Bearer " + "a" * 32}).status_code == 200
    engine.dispose()


def test_archive_upload_and_security_boundaries(tmp_path, monkeypatch):
    client, _, engine = client_for(tmp_path, monkeypatch)
    project_id = client.post("/api/projects", json={"name": "Uploaded"}).json()["id"]
    endpoint = f"/api/datasets/upload?project_id={project_id}&name=Tiny"
    good = client.post(endpoint, content=archive(tiny_zip()), headers={"Content-Type": "application/zip"})
    assert good.status_code == 201, good.text
    assert good.json()["manifest"]["image_count"] == 1
    assert client.get(f"/api/datasets/{good.json()['id']}/samples/1").status_code == 200
    bad_cases = [
        {**tiny_zip(), "../escape.txt": b"bad"},
        {**tiny_zip(), "images/../../escape.txt": b"bad"},
        {**tiny_zip(), "images/evil.php": b"bad"},
        {**tiny_zip(), "images/x:evil.jpg": b"bad"},
    ]
    for entries in bad_cases:
        response = client.post(endpoint, content=archive(entries), headers={"Content-Type": "application/zip"})
        assert response.status_code == 422, response.text
    info = zipfile.ZipInfo("images/link.jpg")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as zipped:
        for name, data in tiny_zip().items():
            zipped.writestr(name, data)
        zipped.writestr(info, "../../outside")
    assert client.post(endpoint, content=output.getvalue(), headers={"Content-Type": "application/zip"}).status_code == 422
    monkeypatch.setattr("visionstress.service.archives.MAX_EXPANDED_BYTES", 100)
    assert client.post(endpoint, content=archive(tiny_zip()), headers={"Content-Type": "application/zip"}).status_code == 422
    monkeypatch.setattr("visionstress.service.archives.MAX_EXPANDED_BYTES", 512 * 1024 * 1024)
    monkeypatch.setattr("visionstress.service.yolo_data.MAX_PIXELS", 1000)
    assert client.post(endpoint, content=archive(tiny_zip()), headers={"Content-Type": "application/zip"}).status_code == 422
    monkeypatch.setattr("visionstress.service.yolo_data.MAX_PIXELS", 30_000_000)
    monkeypatch.setattr("visionstress.service.api.MAX_UPLOAD_BYTES", 50)
    assert client.post(endpoint, content=archive(tiny_zip()), headers={"Content-Type": "application/zip"}).status_code == 413
    engine.dispose()


def test_model_settings_are_bounded_and_snapshotted(tmp_path, monkeypatch):
    assert InferenceSettings(image_size=672, confidence=0.01).image_size == 672
    with pytest.raises(ValueError):
        InferenceSettings(image_size=650)
    with pytest.raises(ValueError):
        InferenceSettings(confidence=0.5)
    client, sessions, engine = client_for(tmp_path, monkeypatch)
    root = tmp_path / "data" / "tiny"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "classes.json").write_text('["object"]', encoding="utf-8")
    for index in range(2):
        cv2.imwrite(str(root / "images" / f"{index}.jpg"), np.full((40, 50, 3), index * 30 + 40, np.uint8))
        (root / "labels" / f"{index}.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    manifest = validate_yolo_dataset(root, tmp_path / "data")
    custom = {"image_size": 672, "confidence": 0.01, "nms_iou": 0.65, "max_detections": 200}
    with sessions.begin() as db:
        db.add(Project(id=1, name="Settings", description=""))
        db.add(Dataset(id=1, project_id=1, name="Tiny", root=str(root), digest=manifest["hash"], manifest=manifest))
        db.add(RegisteredModel(id=1, project_id=1, name="approved", path="unused", digest="hash", provenance="test", classes=["object"], inference=custom))
    assert client.get("/api/models?project_id=1").json()[0]["inference"] == custom
    response = client.post("/api/evaluations", json={"project_id": 1, "dataset_id": 1, "model_id": 1})
    assert response.status_code == 202
    assert response.json()["spec"]["inference"] == custom
    engine.dispose()


def test_analytics_and_failure_repeatability_use_measured_jobs(tmp_path, monkeypatch):
    client, sessions, engine = client_for(tmp_path, monkeypatch)
    root = tmp_path / "data" / "tiny"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "classes.json").write_text('["object"]', encoding="utf-8")
    for index in range(3):
        cv2.imwrite(str(root / "images" / f"{index}.jpg"), np.full((40, 50, 3), index * 30 + 40, np.uint8))
        (root / "labels" / f"{index}.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    manifest = validate_yolo_dataset(root, tmp_path / "data")
    ids = manifest["split"]["validation"]
    result = {"image_count": len(ids), "baseline": {"map50_95": 0.5, "map50": 0.6, "precision": 0.7, "recall": 0.8, "per_class": {"object": {"ap50_95": 0.5, "ground_truth_count": 6}}}, "stressed": {"map50_95": 0.4, "map50": 0.5, "precision": 0.6, "recall": 0.7, "per_class": {"object": {"ap50_95": 0.4}}}}
    with sessions.begin() as db:
        db.add(Project(id=1, name="Analytics", description=""))
        db.add(Dataset(id=1, project_id=1, name="Tiny", root=str(root), digest=manifest["hash"], manifest=manifest))
        db.add(RegisteredModel(id=1, project_id=1, name="Approved", path="unused", digest="hash", provenance="test", classes=["object"]))
        for job_id, stress in ((1, "brightness"), (2, "jpeg")):
            db.add(Job(id=job_id, project_id=1, dataset_id=1, model_id=1, status="completed", progress=100, attempt=1, spec={"stress": stress, "severity": 2, "seed": 42, "max_images": 2}, result=result))
    store = LocalArtifactStore(tmp_path / "outputs")
    for job_id in (1, 2):
        store.write_json(job_id, "failure_examples.json", [{"image_id": image_id, "score": 3 if image_id == ids[0] else 0, "baseline": {}, "stressed": {}} for image_id in ids])
    rows = client.get("/api/analytics?project_id=1").json()["runs"]
    assert len(rows) == 2
    assert rows[0]["per_class"]["object"]["stressed"] == 0.4
    assert rows[0]["cohort"] != rows[1]["cohort"]
    explorer = client.get("/api/jobs/1/failures")
    assert explorer.status_code == 200, explorer.text
    failure = explorer.json()["failures"][0]
    assert failure["repeatability"] == {"failure_runs": 2, "evaluated_runs": 2, "fraction": 1.0, "conditions": ["brightness:2", "jpeg:2"]}
    assert explorer.json()["clusters"][0]["image_ids"] == [ids[0]]
    engine.dispose()
