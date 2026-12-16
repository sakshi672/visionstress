"""Measured dashboard summaries and deterministic failure exploration."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
from sqlalchemy import select

from visionstress.dataset import sha256
from .tables import Dataset, Job, RegisteredModel
from .inference import validated_inference


def _selected_images(job: Job, dataset: Dataset) -> list[int]:
    return job.spec.get("image_ids") or dataset.manifest["split"]["validation"][:job.spec.get("max_images", 12)]


def _cohort_key(job: Job, dataset: Dataset) -> str:
    same_inputs = {
        "dataset": dataset.digest,
        "image_ids": _selected_images(job, dataset),
        "stress": job.spec["stress"],
        "severity": job.spec["severity"],
        "seed": job.spec["seed"],
        "inference": validated_inference(job.spec.get("inference")),
    }
    return hashlib.sha256(json.dumps(same_inputs, sort_keys=True).encode()).hexdigest()[:16]


def analytics(db, project_id: int) -> dict:
    jobs = db.scalars(select(Job).where(Job.project_id == project_id, Job.status == "completed").order_by(Job.id.desc()).limit(200)).all()
    rows = []
    for job in jobs:
        if not job.result or "baseline" not in job.result or "stressed" not in job.result:
            continue
        dataset = db.get(Dataset, job.dataset_id)
        model = db.get(RegisteredModel, job.model_id)
        before, after = job.result["baseline"], job.result["stressed"]
        rows.append({
            "job_id": job.id, "dataset_id": dataset.id, "dataset": dataset.name, "dataset_digest": dataset.digest,
            "model_id": model.id, "model": model.name, "model_digest": model.digest,
            "cohort": _cohort_key(job, dataset), "stress": job.spec["stress"], "severity": job.spec["severity"],
            "image_count": job.result["image_count"],
            "baseline": {key: before.get(key) for key in ("map50_95", "map50", "precision", "recall")},
            "stressed": {key: after.get(key) for key in ("map50_95", "map50", "precision", "recall")},
            "per_class": {name: {"baseline": values.get("ap50_95"), "stressed": after.get("per_class", {}).get(name, {}).get("ap50_95"), "count": values.get("ground_truth_count")} for name, values in before.get("per_class", {}).items()},
        })
    return {"runs": rows, "limited_to_recent_jobs": 200}


def _dhash(path: Path, expected_hash: str) -> int:
    if not path.is_file() or sha256(path) != expected_hash:
        raise ValueError("Dataset image changed since registration")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Dataset image became unreadable")
    pixels = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.flat:
        value = (value << 1) | int(bit)
    return value


def failure_explorer(db, store, job: Job) -> dict:
    if job.status != "completed" or not job.result:
        raise ValueError("Failure explorer requires a completed job")
    dataset = db.get(Dataset, job.dataset_id)
    ranked = json.loads(store.get(job.id, "failure_examples.json").read_text(encoding="utf-8"))
    image_info = {item["id"]: item for item in dataset.manifest["images"]}
    related = db.scalars(select(Job).where(Job.project_id == job.project_id, Job.status == "completed").order_by(Job.id.desc()).limit(200)).all()
    history = defaultdict(lambda: {"evaluated_runs": 0, "failure_runs": 0, "conditions": set()})
    for other in related:
        other_dataset = db.get(Dataset, other.dataset_id)
        if other_dataset.digest != dataset.digest:
            continue
        try:
            examples = json.loads(store.get(other.id, "failure_examples.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        for item in examples:
            entry = history[item["image_id"]]
            entry["evaluated_runs"] += 1
            if item["score"] > 0:
                entry["failure_runs"] += 1
                entry["conditions"].add(f"{other.spec['stress']}:{other.spec['severity']}")
    failures = [dict(item) for item in ranked if item["score"] > 0]
    hashes = {}
    for item in failures:
        image = image_info[item["image_id"]]
        hashes[item["image_id"]] = _dhash(Path(dataset.root) / "images" / image["file_name"], image["image_sha256"])
    parent = {image_id: image_id for image_id in hashes}

    def root(image_id):
        while parent[image_id] != image_id:
            parent[image_id] = parent[parent[image_id]]
            image_id = parent[image_id]
        return image_id

    ids = sorted(hashes)
    for index, left in enumerate(ids):
        for right in ids[index + 1:]:
            if (hashes[left] ^ hashes[right]).bit_count() <= 8:
                parent[root(right)] = root(left)
    grouped = defaultdict(list)
    for image_id in ids:
        grouped[root(image_id)].append(image_id)
    clusters = sorted(({"id": min(members), "image_ids": sorted(members), "size": len(members)} for members in grouped.values()), key=lambda item: (-item["size"], item["id"]))
    cluster_by_image = {image_id: cluster for cluster in clusters for image_id in cluster["image_ids"]}
    for item in failures:
        image_id = item["image_id"]
        counts = history[image_id]
        item["repeatability"] = {"failure_runs": counts["failure_runs"], "evaluated_runs": counts["evaluated_runs"], "fraction": counts["failure_runs"] / counts["evaluated_runs"] if counts["evaluated_runs"] else None, "conditions": sorted(counts["conditions"])}
        item["cluster_id"] = cluster_by_image[image_id]["id"]
        item["cluster_size"] = cluster_by_image[image_id]["size"]
    failures.sort(key=lambda item: (-item["repeatability"]["fraction"], -item["score"], item["image_id"]))
    return {"job_id": job.id, "failures": failures, "clusters": clusters, "visual_method": "64-bit difference hash of original grayscale images; connected groups at Hamming distance <= 8", "limited_to_recent_jobs": 200}
