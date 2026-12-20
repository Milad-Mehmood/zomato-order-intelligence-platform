"""Cache only the four public files needed per model and verify their identity."""
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from huggingface_hub import hf_hub_url


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checkpoint(repo):
    name = repo.split("/")[-1]
    supplied = os.getenv("SUPPORT_MODELS")
    directory = Path(supplied or ".cache/support") / name
    manifest = json.loads(Path("app/checkpoint_hashes.json").read_text())
    directory.mkdir(exist_ok=True, parents=True)
    for filename, expected in manifest[name].items():
        path = directory / filename
        if not path.exists() and not supplied:
            with NamedTemporaryFile(dir=directory, delete=False) as stream:
                staged = Path(stream.name)
                try:
                    with urlopen(hf_hub_url(repo, filename), timeout=180) as source:
                        copyfileobj(source, stream)
                    stream.flush()
                    if digest(staged) != expected:
                        raise OSError(f"Upstream checkpoint changed: {repo}/{filename}")
                    staged.replace(path)
                finally:
                    staged.unlink(missing_ok=True)
        elif digest(path) != expected:
            raise OSError(f"Checkpoint mismatch: {path}")
    return directory
