"""Fetch and verify the pinned model in the Docker build stage."""
import hashlib
import json
from pathlib import Path
import shutil

from huggingface_hub import snapshot_download

config_dir = Path(__file__).parent
checkpoint = json.loads((config_dir / "checkpoint.json").read_text())
secret = Path("/run/secrets/hf_token")
token = secret.read_text().strip() if secret.is_file() else False
model_dir = Path("/models/step121")
try:
    snapshot_download(
        repo_id=checkpoint["repo"],
        revision=checkpoint["revision"],
        token=token,
        local_dir=model_dir,
        allow_patterns=list(checkpoint["files"]),
        max_workers=4,
    )
except Exception as exc:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    raise SystemExit(f"Hugging Face download failed ({type(exc).__name__}, HTTP {status})") from None
for name, expected in checkpoint["files"].items():
    with (model_dir / name).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise SystemExit(f"Checkpoint SHA-256 mismatch: {name}")
shutil.rmtree(model_dir / ".cache", ignore_errors=True)
