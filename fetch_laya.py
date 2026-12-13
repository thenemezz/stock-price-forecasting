"""Fetch the frozen encoder from the revision recorded in checkpoint 3."""

import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen


def download() -> None:
    with tarfile.open("checkpoint3-laya-repro.tar.gz") as archive:
        receipt = archive.extractfile("laya_extraction_receipt.json")
        if receipt is None:
            raise ValueError("Missing extraction receipt")
        model = json.load(receipt)["model"]

    base = f"https://huggingface.co/{model['model']}/resolve/{model['revision']}"
    for name in ("encoder/config.json", "tokenizer/tokenizer.json", "model.safetensors"):
        target = Path("laya") / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(f"{base}/{name}", timeout=120) as response, target.open("wb") as out:
            shutil.copyfileobj(response, out)
        with target.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != model["assets"][name]["sha256"]:
                raise ValueError(f"Wrong SHA-256 for {name}")


if __name__ == "__main__":
    download()
