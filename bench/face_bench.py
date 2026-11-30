"""Open-set face identification benchmark: Memento against reference pipelines.

Dataset: LFW (funneled), downloaded at run time into `MEMENTO_BENCH_CACHE`
(default `~/.cache/memento`), never committed. Identities are split into dev and
held-out halves with a fixed seed; thresholds are tuned on dev only.

    python bench/face_bench.py embed --pipeline memento
    python bench/face_bench.py report --out bench/results/face.json

Protocol per trial: 8 enrolled identities, 4 clean enrolment photos each, the
other photos of these identities are genuine probes; every photo of people who
are not enrolled is a stranger probe. Probes are evaluated clean and under
synthetic first-person degradations.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib import request

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SEED = 20261130
CACHE = Path(os.getenv("MEMENTO_BENCH_CACHE") or Path.home() / ".cache" / "memento")
LFW_DIR = CACHE / "datasets" / "lfw_home" / "lfw_funneled"
EMB_DIR = CACHE / "bench" / "face"
SYNTHETIC = ("motion_blur", "low_light", "distance", "occlusion")
CONDITIONS = ("clean", *SYNTHETIC)
REPORT_CONDITIONS = (*CONDITIONS, "side_view")
MIN_IMAGES = 8
MAX_IMAGES = 12
STRANGERS_PER_SPLIT = 1200
ENROLLED = 8
ENROL_PHOTOS = 4
TRIALS = 200
TARGET_FAR = 1e-3


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def ensure_lfw() -> None:
    if LFW_DIR.exists():
        return
    from sklearn.datasets import fetch_lfw_people

    fetch_lfw_people(data_home=str(CACHE / "datasets"), funneled=True, download_if_missing=True, min_faces_per_person=100)


def build_protocol() -> dict:
    """Deterministic identity split. Returns image lists per split."""

    ensure_lfw()
    rng = np.random.default_rng(SEED)
    people = sorted(p.name for p in LFW_DIR.iterdir() if p.is_dir())
    images = {name: sorted(f.name for f in (LFW_DIR / name).glob("*.jpg")) for name in people}
    eligible = [n for n in people if len(images[n]) >= MIN_IMAGES]
    singles = [n for n in people if len(images[n]) == 1]
    rng.shuffle(eligible)
    rng.shuffle(singles)
    half = len(eligible) // 2
    protocol = {}
    for split, ids, strangers in (
        ("dev", eligible[:half], singles[:STRANGERS_PER_SPLIT]),
        ("heldout", eligible[half:], singles[STRANGERS_PER_SPLIT : 2 * STRANGERS_PER_SPLIT]),
    ):
        known = {}
        for name in sorted(ids):
            files = list(images[name])
            rng.shuffle(files)
            known[name] = [f"{name}/{f}" for f in sorted(files[:MAX_IMAGES])]
        protocol[split] = {"identities": known, "strangers": sorted(f"{n}/{images[n][0]}" for n in strangers)}
    return protocol


def all_images(protocol: dict) -> list[str]:
    names = []
    for split in protocol.values():
        for files in split["identities"].values():
            names.extend(files)
        names.extend(split["strangers"])
    return sorted(names)


# --------------------------------------------------------------------------
# First-person degradations (seeded per image)
# --------------------------------------------------------------------------
def degrade(image: np.ndarray, condition: str, name: str) -> np.ndarray:
    import cv2

    if condition == "clean":
        return image
    rng = np.random.default_rng(int(hashlib.sha256(f"{SEED}:{condition}:{name}".encode()).hexdigest()[:12], 16))
    if condition == "motion_blur":
        length = int(rng.integers(9, 16))
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2, :] = 1.0 / length
        rotation = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
        kernel = cv2.warpAffine(kernel, rotation, (length, length))
        kernel /= max(kernel.sum(), 1e-6)
        return cv2.filter2D(image, -1, kernel)
    if condition == "low_light":
        gain = float(rng.uniform(0.12, 0.25))
        dark = image.astype(np.float32) * gain + rng.normal(0.0, float(rng.uniform(4, 8)), image.shape)
        return np.clip(dark, 0, 255).astype(np.uint8)
    if condition == "distance":
        factor = float(rng.uniform(3.0, 4.0))
        height, width = image.shape[:2]
        small = cv2.resize(image, (int(width / factor), int(height / factor)), interpolation=cv2.INTER_AREA)
        _, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])
        return cv2.resize(cv2.imdecode(encoded, cv2.IMREAD_COLOR), (width, height), interpolation=cv2.INTER_LINEAR)
    if condition == "occlusion":
        # LFW faces are centred: cover the lower face (mask, scarf, hand) with a flat patch.
        out = image.copy()
        height, width = image.shape[:2]
        cx = width // 2 + int(rng.integers(-6, 7))
        top = int(height * 0.56) + int(rng.integers(-5, 6))
        half_w = int(width * 0.2)
        colour = [int(v) for v in rng.integers(20, 220, 3)]
        cv2.rectangle(out, (cx - half_w, top), (cx + half_w, top + int(height * 0.2)), colour, -1)
        return out
    raise ValueError(condition)


# --------------------------------------------------------------------------
# Pipelines. Each returns (embedding or None, extra) for the most central face.
# --------------------------------------------------------------------------
def _central(boxes: list[tuple[float, float, float, float]], shape) -> int:
    cy, cx = shape[0] / 2, shape[1] / 2
    return int(np.argmin([(x + w / 2 - cx) ** 2 + (y + h / 2 - cy) ** 2 for x, y, w, h in boxes]))


class MementoPipeline:
    """YuNet + SFace as shipped in memento.vision (mirror-averaged embedding)."""

    name = "memento"
    licence = "YuNet MIT, SFace Apache-2.0 (OpenCV Zoo)"
    metric = "cosine"
    flip = True

    def __init__(self) -> None:
        import cv2

        from memento.vision.faces import FaceEngine

        cv2.setNumThreads(2)
        self.engine = FaceEngine(flip_augment=self.flip, score_threshold=0.5)

    def embed(self, image):
        detections = self.engine.detect(image)
        if not detections:
            return None, {}
        detection = detections[_central([d.box for d in detections], image.shape)]
        observation = self.engine.observe(image, detection)
        return observation.embedding, {"yaw": detection.yaw_proxy, "quality": observation.quality}


class SFacePlainPipeline(MementoPipeline):
    """YuNet + SFace, single pass, as in the OpenCV Zoo demo."""

    name = "sface_plain"
    flip = False


class FacenetPipeline:
    name = "facenet"
    licence = "facenet-pytorch MIT, weights trained on VGGFace2"
    metric = "cosine"

    def __init__(self) -> None:
        from facenet_pytorch import MTCNN, InceptionResnetV1
        import torch

        torch.set_num_threads(2)
        self.torch = torch
        self.mtcnn = MTCNN(image_size=160, margin=0, keep_all=True, post_process=True, device="cpu")
        self.model = InceptionResnetV1(pretrained="vggface2").eval()

    def embed(self, image):
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        with self.torch.no_grad():
            boxes, _ = self.mtcnn.detect(rgb)
            if boxes is None or len(boxes) == 0:
                return None, {}
            index = _central([(b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in boxes], image.shape)
            faces = self.mtcnn.extract(rgb, boxes[index : index + 1], None)
            vector = self.model(faces.reshape(1, 3, 160, 160))[0].numpy()
        return vector / np.linalg.norm(vector), {}


class DlibPipeline:
    name = "dlib"
    licence = "dlib Boost, models CC0 (davisking/dlib-models)"
    metric = "euclidean"
    files = {
        "shape_predictor_5_face_landmarks.dat": "https://github.com/davisking/dlib-models/raw/master/shape_predictor_5_face_landmarks.dat.bz2",
        "dlib_face_recognition_resnet_model_v1.dat": "https://github.com/davisking/dlib-models/raw/master/dlib_face_recognition_resnet_model_v1.dat.bz2",
    }

    def __init__(self) -> None:
        import dlib

        paths = {}
        for name, url in self.files.items():
            path = CACHE / "models" / "dlib" / name
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with request.urlopen(url, timeout=300) as response:
                    path.write_bytes(bz2.decompress(response.read()))
            paths[name] = str(path)
        self.dlib = dlib
        self.detector = dlib.get_frontal_face_detector()
        self.shape = dlib.shape_predictor(paths["shape_predictor_5_face_landmarks.dat"])
        self.model = dlib.face_recognition_model_v1(paths["dlib_face_recognition_resnet_model_v1.dat"])

    def embed(self, image):
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        rects = self.detector(rgb, 1)
        if not rects:
            return None, {}
        index = _central([(r.left(), r.top(), r.width(), r.height()) for r in rects], image.shape)
        shape = self.shape(rgb, rects[index])
        return np.asarray(self.model.compute_face_descriptor(rgb, shape), dtype=np.float32), {}


class InsightFacePipeline:
    """Reference only: buffalo_l weights are for non-commercial research."""

    name = "insightface"
    licence = "code MIT, buffalo_l weights non-commercial research only (reference, not shipped)"
    metric = "cosine"

    def __init__(self) -> None:
        from insightface.app import FaceAnalysis
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 3
        self.app = FaceAnalysis(
            name="buffalo_l",
            root=str(CACHE / "models" / "insightface"),
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=(320, 320))

    def embed(self, image):
        faces = self.app.get(image)
        if not faces:
            return None, {}
        boxes = [(f.bbox[0], f.bbox[1], f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]) for f in faces]
        return faces[_central(boxes, image.shape)].normed_embedding.astype(np.float32), {}


PIPELINES = {p.name: p for p in (MementoPipeline, SFacePlainPipeline, FacenetPipeline, DlibPipeline, InsightFacePipeline)}


def embed_command(pipeline_name: str, limit: int | None = None, conditions: tuple[str, ...] = CONDITIONS) -> None:
    import cv2

    protocol = build_protocol()
    names = all_images(protocol)[:limit]
    pipeline = PIPELINES[pipeline_name]()
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    for condition in conditions:
        out = EMB_DIR / f"{pipeline_name}_{condition}.npz"
        if out.exists() and limit is None:
            continue
        vectors, found, yaws, elapsed = [], [], [], []
        for name in names:
            image = degrade(cv2.imread(str(LFW_DIR / name)), condition, name)
            start = time.perf_counter()
            vector, extra = pipeline.embed(image)
            elapsed.append(time.perf_counter() - start)
            found.append(vector is not None)
            vectors.append(vector)
            yaws.append(extra.get("yaw", np.nan))
        size = next(v.shape[0] for v in vectors if v is not None)
        matrix = np.stack([v if v is not None else np.zeros(size, np.float32) for v in vectors])
        print(f"{pipeline_name} {condition}: detected {np.mean(found):.3f}, {1000 * np.median(elapsed):.1f} ms/image", flush=True)
        if limit is None:
            np.savez_compressed(out, names=np.array(names), vectors=matrix, found=np.array(found), yaw=np.array(yaws), ms=1000 * np.median(elapsed))


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
SCORERS = ("max", "centroid", "max+centroid")


def score_matrix(probes: np.ndarray, templates: list[np.ndarray], metric: str, scorer: str) -> np.ndarray:
    """Scores of each probe against each enrolled person (higher is closer)."""

    columns = []
    for person in templates:
        if len(person) == 0:
            columns.append(np.full(len(probes), -np.inf))
            continue
        if metric == "euclidean":
            distances = np.linalg.norm(probes[:, None, :] - person[None, :, :], axis=2)
            columns.append(-distances.min(axis=1))
            continue
        best = (probes @ person.T).max(axis=1)
        centroid = person.mean(axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-9)
        centre = probes @ centroid
        columns.append({"max": best, "centroid": centre, "max+centroid": 0.5 * best + 0.5 * centre}[scorer])
    return np.stack(columns, axis=1)


class Embeddings:
    def __init__(self, pipeline: str) -> None:
        self.by_condition = {}
        for condition in CONDITIONS:
            data = np.load(EMB_DIR / f"{pipeline}_{condition}.npz")
            self.index = {str(n): i for i, n in enumerate(data["names"])}
            self.by_condition[condition] = (data["vectors"], data["found"])
            self.ms = float(data["ms"]) if condition == "clean" else getattr(self, "ms", 0.0)

    def get(self, names: list[str], condition: str):
        rows = [self.index[n] for n in names]
        vectors, found = self.by_condition[condition]
        return vectors[rows], found[rows]


def make_trials(split: dict, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    identities = sorted(split["identities"])
    trials = []
    for _ in range(TRIALS):
        enrolled = list(rng.choice(identities, ENROLLED, replace=False))
        gallery, probes, labels = [], [], []
        for label, name in enumerate(enrolled):
            files = list(split["identities"][name])
            rng.shuffle(files)
            gallery.append(files[:ENROL_PHOTOS])
            probes.extend(files[ENROL_PHOTOS:])
            labels.extend([label] * (len(files) - ENROL_PHOTOS))
        strangers = list(split["strangers"])
        for name in identities:
            if name not in enrolled:
                strangers.extend(split["identities"][name])
        trials.append({"gallery": gallery, "probes": probes, "labels": np.array(labels), "strangers": strangers})
    return trials


def run_trials(emb: Embeddings, trials: list[dict], condition: str, metric: str, scorer: str, margin: float, side: set[str] | None):
    """Per trial: genuine decision scores (-inf when rank-1 is wrong), rank-1 flags, stranger scores."""

    source = "clean" if condition == "side_view" else condition
    out = []
    for trial in trials:
        templates = []
        for files in trial["gallery"]:
            vectors, found = emb.get(files, "clean")
            templates.append(vectors[found])
        probes, labels, strangers = trial["probes"], trial["labels"], trial["strangers"]
        if condition == "side_view":
            keep = np.array([p in side for p in probes])
            probes, labels = [p for p, k in zip(probes, keep, strict=True) if k], labels[keep]
            strangers = [s for s in strangers if s in side]
        results = []
        for names in (probes, strangers):
            vectors, found = emb.get(names, source)
            scores = score_matrix(vectors, templates, metric, scorer)
            order = np.sort(scores, axis=1)
            best, second = order[:, -1], order[:, -2]
            top = scores.argmax(axis=1)
            decision = np.where((best - second >= margin) & found, best, -np.inf)
            results.append((decision, top, found))
        (g_dec, g_top, g_found), (s_dec, _, _) = results
        correct = (g_top == labels) & g_found
        out.append({"genuine": np.where(correct, g_dec, -np.inf), "rank1": correct, "strangers": s_dec})
    return out


def threshold_at_far(stranger_scores: np.ndarray, far: float) -> float:
    """Smallest threshold whose false identification rate is at most `far`."""

    ordered = np.sort(stranger_scores)[::-1]
    allowed = int(np.floor(far * len(ordered)))
    return float(np.nextafter(ordered[allowed], np.inf)) if allowed < len(ordered) else -np.inf


def metrics_at(results: list[dict], threshold: float) -> tuple[float, float]:
    genuine = np.concatenate([r["genuine"] for r in results])
    strangers = np.concatenate([r["strangers"] for r in results])
    return float((genuine >= threshold).mean()), float((strangers >= threshold).mean())


def fir_at_tar(results: list[dict], tar: float) -> float:
    genuine = np.sort(np.concatenate([r["genuine"] for r in results]))[::-1]
    count = int(np.ceil(tar * len(genuine)))
    if count > len(genuine) or not np.isfinite(genuine[count - 1]):
        return float("nan")
    strangers = np.concatenate([r["strangers"] for r in results])
    return float((strangers >= genuine[count - 1]).mean())


def bootstrap(results: list[dict], function, *, samples: int = 300, seed: int = SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        picked = [results[i] for i in rng.integers(0, len(results), len(results))]
        values.append(function(picked))
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def tar_at_far(results: list[dict]) -> float:
    return metrics_at(results, threshold_at_far(np.concatenate([r["strangers"] for r in results]), TARGET_FAR))[0]


def rank1(results: list[dict]) -> float:
    return float(np.concatenate([r["rank1"] for r in results]).mean())


def side_view_set(protocol: dict) -> set[str]:
    """Probes in the top fifth of the YuNet yaw proxy on clean images (natural side views)."""

    data = np.load(EMB_DIR / "memento_clean.npz")
    yaw = np.where(data["found"], data["yaw"], np.nan)
    cut = np.nanpercentile(yaw, 80)
    return {str(n) for n, y in zip(data["names"], yaw, strict=True) if y >= cut}


def evaluate(pipeline: str, protocol: dict, side: set[str], *, scorer: str, margin: float, splits=("dev", "heldout")) -> dict:
    emb = Embeddings(pipeline)
    metric = PIPELINES[pipeline].metric
    out = {"pipeline": pipeline, "scorer": scorer, "margin": margin, "ms_per_image": emb.ms, "licence": PIPELINES[pipeline].licence}
    cache = {}
    for index, split in enumerate(splits):
        trials = make_trials(protocol[split], SEED + index)
        cache[split] = {c: run_trials(emb, trials, c, metric, scorer, margin, side) for c in REPORT_CONDITIONS}
    # Operating threshold: FAR <= 1e-3 on dev strangers pooled over every condition.
    dev_strangers = np.concatenate([r["strangers"] for c in REPORT_CONDITIONS for r in cache["dev"][c]])
    operating = threshold_at_far(dev_strangers, TARGET_FAR)
    out["operating_threshold"] = operating
    for split in splits:
        out[split] = {}
        for condition in REPORT_CONDITIONS:
            results = cache[split][condition]
            tar, fir = metrics_at(results, operating)
            out[split][condition] = {
                "rank1": rank1(results),
                "rank1_ci": bootstrap(results, rank1),
                "tar_at_far_1e-3": tar_at_far(results),
                "tar_at_far_1e-3_ci": bootstrap(results, tar_at_far),
                "tar_at_operating": tar,
                "tar_at_operating_ci": bootstrap(results, lambda r: metrics_at(r, operating)[0]),
                "false_identification_at_operating": fir,
                "false_identification_at_operating_ci": bootstrap(results, lambda r: metrics_at(r, operating)[1]),
                "genuine_probes": int(sum(len(r["genuine"]) for r in results)),
                "stranger_probes": int(sum(len(r["strangers"]) for r in results)),
            }
        out[f"{split}_results"] = cache[split]
    return out


def report_command(out_path: Path, pipelines: list[str]) -> None:
    protocol = build_protocol()
    side = side_view_set(protocol)
    report = {
        "dataset": "LFW funneled (evaluation only, downloaded at run time)",
        "seed": SEED,
        "protocol": {
            "enrolled_per_trial": ENROLLED,
            "enrolment_photos": ENROL_PHOTOS,
            "trials": TRIALS,
            "dev_identities": len(protocol["dev"]["identities"]),
            "heldout_identities": len(protocol["heldout"]["identities"]),
            "single_image_strangers_per_split": STRANGERS_PER_SPLIT,
            "ci": "95% percentile bootstrap over trials",
        },
        "pipelines": {},
    }
    raw = {}
    for name in pipelines:
        if not (EMB_DIR / f"{name}_clean.npz").exists():
            continue
        scorer, margin = MEMENTO_SETTINGS if name == "memento" else ("max", 0.0)
        result = evaluate(name, protocol, side, scorer=scorer, margin=margin)
        raw[name] = result.pop("heldout_results")
        result.pop("dev_results")
        report["pipelines"][name] = result
    # False identification on held-out at the TAR Memento reaches at its operating point.
    if "memento" in raw:
        for condition in REPORT_CONDITIONS:
            target = report["pipelines"]["memento"]["heldout"][condition]["tar_at_operating"]
            for name, results in raw.items():
                entry = report["pipelines"][name]["heldout"][condition]
                entry["false_identification_at_memento_tar"] = fir_at_tar(results[condition], target)
                entry["false_identification_at_memento_tar_ci"] = bootstrap(results[condition], lambda r, t=target: fir_at_tar(r, t))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_table(report)


def print_table(report: dict) -> None:
    for condition in REPORT_CONDITIONS:
        print(f"\n[{condition}] held-out")
        print(f"{'pipeline':14s} {'rank1':>7s} {'TAR@1e-3':>9s} {'TAR@op':>7s} {'FIR@op':>9s} {'FIR@eqTAR':>10s}")
        for name, result in report["pipelines"].items():
            e = result["heldout"][condition]
            print(
                f"{name:14s} {e['rank1']:7.3f} {e['tar_at_far_1e-3']:9.3f} {e['tar_at_operating']:7.3f} "
                f"{e['false_identification_at_operating']:9.5f} {e.get('false_identification_at_memento_tar', float('nan')):10.5f}"
            )


# Scorer and margin of the shipped gallery, selected on dev by `tune` (see bench/results/face_tuning.json).
MEMENTO_SETTINGS = ("max+centroid", 0.05)


def tune_command(out_path: Path) -> None:
    """Dev-only selection of scorer and margin for the Memento pipeline."""

    protocol = build_protocol()
    side = side_view_set(protocol)
    rows = []
    for pipeline in ("sface_plain", "memento"):
        if not (EMB_DIR / f"{pipeline}_clean.npz").exists():
            continue
        for scorer in SCORERS:
            for margin in (0.0, 0.03, 0.05, 0.08):
                result = evaluate(pipeline, protocol, side, scorer=scorer, margin=margin, splits=("dev",))
                dev = result["dev"]
                rows.append(
                    {
                        "embedding": pipeline,
                        "scorer": scorer,
                        "margin": margin,
                        "dev_tar_at_operating_mean": float(np.mean([dev[c]["tar_at_operating"] for c in REPORT_CONDITIONS])),
                        "dev_tar_at_far_clean": dev["clean"]["tar_at_far_1e-3"],
                        "dev_fir_at_operating_mean": float(np.mean([dev[c]["false_identification_at_operating"] for c in REPORT_CONDITIONS])),
                        "operating_threshold": result["operating_threshold"],
                    }
                )
                print(rows[-1], flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    embed = sub.add_parser("embed")
    embed.add_argument("--pipeline", choices=sorted(PIPELINES), required=True)
    embed.add_argument("--limit", type=int)
    embed.add_argument("--conditions", nargs="*", choices=CONDITIONS, default=list(CONDITIONS))
    report = sub.add_parser("report")
    report.add_argument("--out", type=Path, default=Path("bench/results/face.json"))
    report.add_argument("--pipelines", nargs="*", default=list(PIPELINES))
    tune = sub.add_parser("tune")
    tune.add_argument("--out", type=Path, default=Path("bench/results/face_tuning.json"))
    args = parser.parse_args()
    if args.command == "embed":
        embed_command(args.pipeline, args.limit, tuple(args.conditions))
    elif args.command == "report":
        report_command(args.out, args.pipelines)
    else:
        tune_command(args.out)


if __name__ == "__main__":
    main()
