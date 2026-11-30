"""Model files used by the recognition chain: source, checksum and licence.

Nothing here is committed to the repository. Files are downloaded on first use
into `MEMENTO_MODEL_DIR` (default `~/.cache/memento/models`) and verified.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from urllib import request


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str
    licence: str
    licence_url: str


YUNET = ModelFile(
    name="face_detection_yunet_2023mar.onnx",
    url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    licence="MIT",
    licence_url="https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE",
)
SFACE = ModelFile(
    name="face_recognition_sface_2021dec.onnx",
    url="https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    licence="Apache-2.0",
    licence_url="https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE",
)
MOBILENET = ModelFile(
    name="image_classification_mobilenetv2_2022apr.onnx",
    url="https://github.com/opencv/opencv_zoo/raw/main/models/image_classification_mobilenet/image_classification_mobilenetv2_2022apr.onnx",
    sha256="c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5",
    licence="Apache-2.0",
    licence_url="https://github.com/opencv/opencv_zoo/blob/main/models/image_classification_mobilenet/LICENSE",
)


def model_dir() -> Path:
    return Path(os.getenv("MEMENTO_MODEL_DIR") or Path.home() / ".cache" / "memento" / "models")


def ensure_model(model: ModelFile) -> Path:
    """Return the local path of a model file, downloading and verifying it if needed."""

    path = model_dir() / model.name
    if path.exists() and _sha256(path) == model.sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with request.urlopen(model.url, timeout=120) as response, open(temporary, "wb") as handle:
        while block := response.read(1 << 20):
            handle.write(block)
    digest = _sha256(temporary)
    if digest != model.sha256:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch for {model.name}: {digest}")
    temporary.replace(path)
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()
