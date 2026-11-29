"""The chain store on GitHub: releases as GitHub Releases, state committed to git.

Same four methods as state.LocalStore (publish, fetch, read_state, write_state),
so chain.run_job runs unchanged against either.

  * A release is created as a DRAFT with every file attached, then published.
    Drafts are invisible to fetch and to the existence check, so a job killed
    mid-upload leaves no half release; the next publish of the same tag deletes
    the stale draft first. A published release is never replaced.
  * MANIFEST.json (SHA-256 and size of every file) is attached to the release
    and every file is checked against it on fetch.
  * The state file lives at state/<chain>.json in the repo checkout. It is
    written only after its release is published, committed, and pushed; a push
    that loses a race with another chain's commit is rebased and retried.

GhCli talks to GitHub through the `gh` command (preinstalled on GitHub's
runners, authenticated by the GH_TOKEN environment variable). Tests pass a fake
with the same methods.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .state import StoreError, sha256_file

_BAD_NAMES = ("", ".", "..", "MANIFEST.json")


class GhCli:
    """The few `gh release` operations the store needs, for one repository."""

    def __init__(self, repo: str, gh: str = "gh"):
        self.repo = repo
        self.gh = gh

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        r = subprocess.run([self.gh, *args, "--repo", self.repo], capture_output=True, text=True)
        if check and r.returncode != 0:
            raise StoreError(f"gh {args[0]} {args[1]} failed: {r.stderr.strip()[-500:]}")
        return r

    def status(self, tag: str) -> str | None:
        """'published', 'draft', or None when no release has this tag."""
        r = self._run("release", "view", tag, "--json", "isDraft", check=False)
        if r.returncode != 0:
            if "not found" in r.stderr.lower():
                return None
            raise StoreError(f"gh release view {tag} failed: {r.stderr.strip()[-500:]}")
        return "draft" if json.loads(r.stdout)["isDraft"] else "published"

    def create_draft(self, tag: str, paths: list[str], notes: str) -> None:
        self._run("release", "create", tag, *paths, "--draft", "--title", tag, "--notes", notes)

    def publish(self, tag: str) -> None:
        self._run("release", "edit", tag, "--draft=false")

    def delete(self, tag: str) -> None:
        self._run("release", "delete", tag, "--yes")      # drafts have no git tag yet

    def download(self, tag: str, dest: str) -> None:
        self._run("release", "download", tag, "--dir", dest, "--clobber")


class GitHubStore:
    def __init__(self, api, checkout, *, push: bool = True, git: str = "git", log=print):
        self.api = api
        self.checkout = Path(checkout)
        self.push = push
        self.git = git
        self.log = log

    # -- releases -------------------------------------------------------
    def publish(self, tag: str, files: dict[str, str], meta: dict) -> dict:
        status = self.api.status(tag)
        if status == "published":
            raise StoreError(f"release {tag} already exists (releases are immutable)")
        if status == "draft":
            self.log(f"deleting stale draft release {tag} left by an interrupted job")
            self.api.delete(tag)
        tmp = Path(tempfile.mkdtemp(prefix="publish-"))
        try:
            manifest = {"tag": tag, "meta": meta, "files": {}}
            for name, src in files.items():
                if "/" in name or "\\" in name or name in _BAD_NAMES:
                    raise StoreError(f"bad release file name {name!r}")
                shutil.copyfile(src, tmp / name)
                manifest["files"][name] = {"sha256": sha256_file(tmp / name),
                                           "bytes": (tmp / name).stat().st_size}
            (tmp / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
            paths = [str(tmp / n) for n in [*files, "MANIFEST.json"]]
            notes = (f"Automated training release: chain {meta.get('chain')}, "
                     f"iteration {meta.get('iter')}, job {meta.get('job')}. "
                     f"MANIFEST.json lists every file's SHA-256.")
            self.api.create_draft(tag, paths, notes)
            self.api.publish(tag)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return manifest

    def fetch(self, tag: str, dest) -> dict:
        if self.api.status(tag) != "published":
            raise StoreError(f"release {tag} not found")
        tmp = Path(tempfile.mkdtemp(prefix="fetch-"))
        try:
            self.api.download(tag, str(tmp))
            if not (tmp / "MANIFEST.json").is_file():
                raise StoreError(f"release {tag} has no MANIFEST.json")
            manifest = json.loads((tmp / "MANIFEST.json").read_text())
            dest = Path(dest)
            dest.mkdir(parents=True, exist_ok=True)
            for name, rec in manifest["files"].items():
                if "/" in name or "\\" in name or name in _BAD_NAMES:
                    raise StoreError(f"release {tag}: bad file name {name!r} in its manifest")
                if not (tmp / name).is_file():
                    raise StoreError(f"release {tag}: {name} is missing")
                got = sha256_file(tmp / name)
                if got != rec["sha256"]:
                    raise StoreError(f"release {tag}: {name} hash {got[:12]} != manifest "
                                     f"{rec['sha256'][:12]} (corrupt or tampered)")
                shutil.copyfile(tmp / name, dest / name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return manifest

    # -- chain state ----------------------------------------------------
    def _state_path(self, chain: str) -> Path:
        if not chain or "/" in chain or "\\" in chain or chain.startswith("."):
            raise StoreError(f"bad chain name {chain!r}")
        return self.checkout / "state" / f"{chain}.json"

    def read_state(self, chain: str) -> dict | None:
        p = self._state_path(chain)
        return json.loads(p.read_text()) if p.is_file() else None

    def write_state(self, chain: str, state: dict) -> None:
        tag = state.get("latest_tag")
        if tag and self.api.status(tag) != "published":
            raise StoreError(f"state points at release {tag}, which is not published")
        p = self._state_path(chain)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        os.replace(tmp, p)
        rel = p.relative_to(self.checkout).as_posix()
        self._git("add", rel)
        if self._git("diff", "--cached", "--quiet", check=False).returncode == 0:
            return                                  # nothing changed
        self._git("commit", "-q", "-m", f"state: {chain} iter {state.get('iter')} "
                                        f"job {state.get('job')}", "--", rel)
        if self.push:
            self._push()

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        r = subprocess.run([self.git, *args], cwd=self.checkout, capture_output=True, text=True)
        if check and r.returncode != 0:
            raise StoreError(f"git {args[0]} failed: {r.stderr.strip()[-500:]}")
        return r

    def _push(self, attempts: int = 5) -> None:
        for i in range(attempts):
            if self._git("push", "-q", "origin", "HEAD", check=False).returncode == 0:
                return
            self.log(f"state push rejected (attempt {i + 1}); rebasing on the remote")
            self._git("pull", "-q", "--rebase", "origin", self._branch())
        raise StoreError(f"could not push the state commit after {attempts} attempts")

    def _branch(self) -> str:
        return self._git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
