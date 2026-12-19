
"""Retrieve released model artifacts for hosted inference."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

RELEASE_URL = (
    "https://github.com/AI-aishah/CPCS432_Final_Project/"
    "releases/download/v1.0.0-models/"
    "CPCS432_All_Model_Artifacts.zip"
)

SHA256 = (
    "70d3e271c14ca9fe2842a85f3e07ec421"
    "5719b9f8fb769f28ea3c2fbe8fcf527"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def ensure_artifacts() -> Path:
    """Reuse local artifacts or retrieve the published archive."""

    configured = os.environ.get("DENTAL_XRAY_ARTIFACT_ROOT")

    if configured:
        root = Path(configured).expanduser().resolve()
        if root.is_dir() and any(root.iterdir()):
            return root

    for root in (
        PROJECT_ROOT / ".venv" / "artifacts",
        PROJECT_ROOT / "artifacts",
    ):
        if root.is_dir() and any(root.iterdir()):
            os.environ["DENTAL_XRAY_ARTIFACT_ROOT"] = str(root)
            return root

    root = (
        Path.home() / ".cache" / "cpcs432" / "v1.0.0-models"
    )
    marker = root / ".complete"

    if marker.is_file() and marker.read_text().strip() == SHA256:
        os.environ["DENTAL_XRAY_ARTIFACT_ROOT"] = str(root)
        return root

    root.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        tmp = Path(tmp)
        archive = tmp / "artifacts.zip"
        extracted = tmp / "extracted"
        extracted.mkdir()

        digest = hashlib.sha256()

        print("Downloading CPCS432 model artifacts...", flush=True)

        request = urllib.request.Request(
            RELEASE_URL,
            headers={"User-Agent": "CPCS432-Research-Demo"},
        )

        with urllib.request.urlopen(request, timeout=120) as response:
            with archive.open("wb") as output:
                while chunk := response.read(8 * 1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)

        if digest.hexdigest() != SHA256:
            raise RuntimeError("Model archive checksum mismatch.")

        print("Extracting verified model artifacts...", flush=True)

        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                target = (extracted / member.filename).resolve()

                if not target.is_relative_to(extracted.resolve()):
                    raise RuntimeError("Unsafe archive path.")

            zipped.extractall(extracted)

        archive.unlink()

        (extracted / ".complete").write_text(SHA256)

        if root.exists():
            shutil.rmtree(root)

        extracted.rename(root)

    os.environ["DENTAL_XRAY_ARTIFACT_ROOT"] = str(root)

    print("Model artifacts ready.", flush=True)

    return root
