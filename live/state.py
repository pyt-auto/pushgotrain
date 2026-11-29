"""The chain's durable store: immutable releases plus one small state file per chain.

On GitHub (Phase 2) a release is a GitHub Release with its files as assets and
the state file is committed to git. Here, for local development and tests, the
same layout lives in a directory:

    <root>/releases/<tag>/<files...>, MANIFEST.json
    <root>/state/<chain>.json

A release is written to a temporary directory and renamed into place only when
complete, so a job killed mid-publish leaves no half-written release. Every
file's SHA-256 is recorded in MANIFEST.json and checked again on fetch; a
mismatch refuses the release. The state file is replaced atomically and is
written only AFTER its release exists, so it never points at a missing release.

`Store` is the interface the chain uses; `LocalStore` is the directory version.
A GitHub-backed store (gh release create/download) implements the same four
methods in Phase 2.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


class StoreError(RuntimeError):
    pass


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LocalStore:
    def __init__(self, root):
        self.root = Path(root)
        (self.root / "releases").mkdir(parents=True, exist_ok=True)
        (self.root / "state").mkdir(parents=True, exist_ok=True)

    # -- releases -------------------------------------------------------
    def publish(self, tag: str, files: dict[str, str], meta: dict) -> dict:
        """Create release `tag` from {name: local path}; returns its manifest."""
        final = self.root / "releases" / tag
        if final.exists():
            raise StoreError(f"release {tag} already exists (releases are immutable)")
        tmp = Path(tempfile.mkdtemp(prefix=f".{tag}.", dir=self.root / "releases"))
        try:
            manifest = {"tag": tag, "meta": meta, "files": {}}
            for name, src in files.items():
                if "/" in name or "\\" in name or name in ("", ".", "..", "MANIFEST.json"):
                    raise StoreError(f"bad release file name {name!r}")
                shutil.copyfile(src, tmp / name)
                manifest["files"][name] = {"sha256": sha256_file(tmp / name),
                                           "bytes": (tmp / name).stat().st_size}
            (tmp / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
            os.replace(tmp, final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return manifest

    def fetch(self, tag: str, dest) -> dict:
        """Copy release `tag` into `dest`, verifying every hash; returns its manifest."""
        src = self.root / "releases" / tag
        if not (src / "MANIFEST.json").is_file():
            raise StoreError(f"release {tag} not found")
        manifest = json.loads((src / "MANIFEST.json").read_text())
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for name, rec in manifest["files"].items():
            shutil.copyfile(src / name, dest / name)
            got = sha256_file(dest / name)
            if got != rec["sha256"]:
                raise StoreError(f"release {tag}: {name} hash {got[:12]} != manifest "
                                 f"{rec['sha256'][:12]} (corrupt or tampered)")
        return manifest

    def releases(self) -> list[str]:
        return sorted(p.name for p in (self.root / "releases").iterdir()
                      if p.is_dir() and not p.name.startswith("."))

    # -- chain state ----------------------------------------------------
    def read_state(self, chain: str) -> dict | None:
        p = self.root / "state" / f"{chain}.json"
        return json.loads(p.read_text()) if p.is_file() else None

    def write_state(self, chain: str, state: dict) -> None:
        tag = state.get("latest_tag")
        if tag and tag not in self.releases():
            raise StoreError(f"state points at release {tag}, which does not exist")
        p = self.root / "state" / f"{chain}.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2))
        os.replace(tmp, p)
