from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .types import Workload

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
PUBLIC_DATA = Path(__file__).resolve().parents[1] / "public-workloads.json"


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_public_inputs(
    out_path: Path,
    model: str = TARGET,
    revision: str = TARGET_REVISION,
) -> dict[str, Any]:
    """Tokenize the published prompts using the pinned target tokenizer."""

    from transformers import AutoTokenizer

    from benchmark.prepare_inputs import prepare

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    manifest = json.loads(PUBLIC_DATA.read_text(encoding="utf-8"))
    requests = prepare(manifest, tokenizer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(requests, indent=2) + "\n", encoding="utf-8")
    return requests


def load_public_inputs(
    path: Path,
    prepare_if_missing: bool = True,
    model: str = TARGET,
    revision: str = TARGET_REVISION,
) -> dict[str, Any]:
    if not path.exists() and prepare_if_missing:
        return prepare_public_inputs(path, model=model, revision=revision)
    return json.loads(path.read_text(encoding="utf-8"))


def workloads_from_inputs(inputs: dict[str, Any]) -> dict[str, Workload]:
    workloads: dict[str, Workload] = {}
    if "burst" in inputs:
        workloads["burst"] = Workload.from_rows("burst", "burst", inputs["burst"])
    if "pressure" in inputs:
        workloads["pressure"] = Workload.from_rows("pressure", "pressure", inputs["pressure"])
    if not workloads:
        raise ValueError("input file has neither 'burst' nor 'pressure' workloads")
    return workloads
