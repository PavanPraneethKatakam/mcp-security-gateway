"""Download the trained model binaries used for every reported result (model A + Isolation Forest).

The weights are too large for git, so they are attached to the GitHub release ``models-v1``. Each file is
checked against the SHA-256 pinned below before it is installed; a mismatch is refused (the anomaly model is a
joblib pickle, so an unverified file must never be loaded).

    python scripts/download_models.py               # via the GitHub CLI (gh auth login) or GITHUB_TOKEN
    python scripts/download_models.py --from DIR    # files already downloaded from the release page
    python scripts/download_models.py --check       # only verify what is installed

Standard library only, so it runs before or after ``pip install``. To train the models yourself instead:
``python scripts/setup.py --with-injection`` (about 40 minutes on an Apple GPU, longer on CPU).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "PavanPraneethKatakam/mcp-security-gateway"
TAG = "models-v1"

# asset name -> (install path relative to the repository root, SHA-256)
ASSETS = {
    "model.safetensors": (
        "app/models/prompt_classifier/model.safetensors",
        "46ab8e9fda53e48c06c332d8d80cfdcba8a69f1644444744ae950d47cd2606fa",
    ),
    "isolation_forest.joblib": (
        "app/models/anomaly_model/isolation_forest.joblib",
        "61cf7df6f5e9f381121bb3c9f13c33ecae5e3cdefa300e93f624cf1d15dd0a9f",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def installed_ok(name: str) -> bool:
    rel, expected = ASSETS[name]
    path = ROOT / rel
    return path.is_file() and sha256(path) == expected


def fetch_with_gh(dest: Path) -> bool:
    if shutil.which("gh") is None:
        return False
    cmd = ["gh", "release", "download", TAG, "--repo", REPO, "--dir", str(dest), "--clobber"]
    for name in ASSETS:
        cmd += ["--pattern", name]
    print("$", " ".join(cmd))
    return subprocess.run(cmd).returncode == 0


def fetch_with_token(dest: Path, token: str) -> None:
    headers = {"Authorization": f"Bearer {token}", "User-Agent": "download-models",
               "X-GitHub-Api-Version": "2022-11-28"}
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}",
                                 headers={**headers, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        release = json.load(resp)
    by_name = {a["name"]: a["url"] for a in release.get("assets", [])}
    for name in ASSETS:
        if name not in by_name:
            sys.exit(f"release {TAG} has no asset {name}")
        print(f"downloading {name} ...")
        req = urllib.request.Request(by_name[name], headers={**headers, "Accept": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=600) as resp, (dest / name).open("wb") as out:
            shutil.copyfileobj(resp, out, 1 << 20)


def install_from(src: Path) -> None:
    for name, (rel, expected) in ASSETS.items():
        candidate = src / name
        if not candidate.is_file():
            sys.exit(f"missing {candidate}")
        actual = sha256(candidate)
        if actual != expected:
            sys.exit(f"SHA-256 mismatch for {name}: expected {expected}, got {actual}. Not installed.")
        target = ROOT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            target.unlink()
        shutil.copyfile(candidate, target)
        print(f"installed {rel} (sha256 ok)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="src", type=Path, help="directory holding files downloaded by hand")
    parser.add_argument("--check", action="store_true", help="only verify the installed files")
    args = parser.parse_args()

    if args.check or all(installed_ok(n) for n in ASSETS):
        bad = [n for n in ASSETS if not installed_ok(n)]
        for name in ASSETS:
            print(f"{'ok     ' if name not in bad else 'MISSING'}  {ASSETS[name][0]}")
        sys.exit(1 if bad else 0)

    if args.src:
        install_from(args.src)
        return

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        if not fetch_with_gh(dest):
            token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
            if not token:
                sys.exit(
                    "Could not download: install the GitHub CLI and run `gh auth login`, or set GITHUB_TOKEN.\n"
                    f"Alternatively download {', '.join(ASSETS)} from\n"
                    f"  https://github.com/{REPO}/releases/tag/{TAG}\n"
                    "and run: python scripts/download_models.py --from <download folder>"
                )
            fetch_with_token(dest, token)
        install_from(dest)


if __name__ == "__main__":
    main()
