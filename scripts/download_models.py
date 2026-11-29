"""Download the trained model binaries used for every reported result.

* ``model.safetensors``: model A, the DistilBERT classifier (``app/models/prompt_classifier``).
* ``isolation_forest.joblib``: the behavioural anomaly model.
* ``injection_cascade.tar.gz``: candidate O, the default prompt-injection model since it passed the promotion
  gate (reports/experiment_i.md, section 20). It runs model A first and adds a BGE guard, two veto classifiers,
  a sentence embedder and an NLI model (``app/models/injection_cascade``, 1.4 GB unpacked).

The weights are too large for git, so they are attached to the GitHub release ``models-v2``. Each file is
checked against the SHA-256 pinned below before it is installed, and every file in the cascade bundle against
its ``MANIFEST.sha256``; a mismatch is refused (the anomaly model is a joblib pickle, so an unverified file must
never be loaded).

    python scripts/download_models.py                  # public release; falls back to the GitHub CLI or GITHUB_TOKEN
    python scripts/download_models.py --model-a-only   # skip the 1.2 GB cascade; the gateway then serves model A
    python scripts/download_models.py --from DIR       # files already downloaded from the release page
    python scripts/download_models.py --check          # only verify what is installed

Standard library only, so it runs before or after ``python -m pip install``. To train the models yourself instead:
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
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "PavanPraneethKatakam/mcp-security-gateway"
TAG = "models-v2"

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
    # a bundle: unpacked into this directory, then each file checked against its MANIFEST.sha256
    "injection_cascade.tar.gz": (
        "app/models/injection_cascade",
        "ce8e4ea8b62c5a4d6eb0c54ac8bfd55eddc8109ea442e4ec57f9952901435022",
    ),
}
BUNDLES = {"injection_cascade.tar.gz"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_ok(directory: Path) -> bool:
    manifest = directory / "MANIFEST.sha256"
    if not manifest.is_file():
        return False
    entries = [line.split(None, 1) for line in manifest.read_text().splitlines() if line.strip()]
    return bool(entries) and all(
        (directory / rel.strip()).is_file() and sha256(directory / rel.strip()) == digest for digest, rel in entries)


def installed_ok(name: str) -> bool:
    rel, expected = ASSETS[name]
    path = ROOT / rel
    if name in BUNDLES:
        return bundle_ok(path)
    return path.is_file() and sha256(path) == expected


def _safe_members(tar: tarfile.TarFile, top: str) -> list[tarfile.TarInfo]:
    members = tar.getmembers()
    for m in members:
        parts = Path(m.name).parts
        if Path(m.name).is_absolute() or ".." in parts or not parts or parts[0] != top or not (m.isfile() or m.isdir()):
            sys.exit(f"refusing unsafe archive member {m.name!r}")
    return members


def install_bundle(archive: Path, target: Path) -> None:
    """Unpack into a staging directory next to the target, verify every file, then swap it in."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as stage, tarfile.open(archive) as tar:
        members = _safe_members(tar, target.name)
        if hasattr(tarfile, "data_filter"):
            tar.extractall(stage, members=members, filter="data")
        else:                                        # Python < 3.11.4: members were checked above
            tar.extractall(stage, members=members)
        unpacked = Path(stage) / target.name
        if not bundle_ok(unpacked):
            sys.exit(f"{archive.name}: a file does not match MANIFEST.sha256. Not installed.")
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        unpacked.rename(target)


def fetch_public(dest: Path, names: list[str]) -> bool:
    """Download from the public release URL (no sign-in needed). False if any file fails."""
    for name in names:
        url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
        print(f"downloading {name} ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "download-models"})
            with urllib.request.urlopen(req, timeout=1800) as resp, (dest / name).open("wb") as out:
                shutil.copyfileobj(resp, out, 1 << 20)
        except OSError as exc:  # URLError/HTTPError and disk errors
            print(f"public download of {name} failed ({exc}); trying the GitHub CLI or GITHUB_TOKEN")
            return False
    return True


def fetch_with_gh(dest: Path, names: list[str]) -> bool:
    if shutil.which("gh") is None:
        return False
    cmd = ["gh", "release", "download", TAG, "--repo", REPO, "--dir", str(dest), "--clobber"]
    for name in names:
        cmd += ["--pattern", name]
    print("$", " ".join(cmd))
    return subprocess.run(cmd).returncode == 0


def fetch_with_token(dest: Path, token: str, names: list[str]) -> None:
    headers = {"Authorization": f"Bearer {token}", "User-Agent": "download-models",
               "X-GitHub-Api-Version": "2022-11-28"}
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}",
                                 headers={**headers, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        release = json.load(resp)
    by_name = {a["name"]: a["url"] for a in release.get("assets", [])}
    for name in names:
        if name not in by_name:
            sys.exit(f"release {TAG} has no asset {name}")
        print(f"downloading {name} ...")
        req = urllib.request.Request(by_name[name], headers={**headers, "Accept": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=1800) as resp, (dest / name).open("wb") as out:
            shutil.copyfileobj(resp, out, 1 << 20)


def install_from(src: Path, names: list[str]) -> None:
    for name in names:
        rel, expected = ASSETS[name]
        candidate = src / name
        if not candidate.is_file():
            sys.exit(f"missing {candidate}")
        actual = sha256(candidate)
        if actual != expected:
            sys.exit(f"SHA-256 mismatch for {name}: expected {expected}, got {actual}. Not installed.")
        target = ROOT / rel
        if name in BUNDLES:
            install_bundle(candidate, target)
            print(f"installed {rel}/ (sha256 ok, every file matches MANIFEST.sha256)")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            target.unlink()
        shutil.copyfile(candidate, target)
        print(f"installed {rel} (sha256 ok)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="src", type=Path, help="directory holding files downloaded by hand")
    parser.add_argument("--check", action="store_true", help="only verify the installed files")
    parser.add_argument("--model-a-only", action="store_true",
                        help="skip the O cascade bundle (the gateway then serves model A, the pre-O default)")
    args = parser.parse_args()
    names = [n for n in ASSETS if not (args.model_a_only and n in BUNDLES)]

    if args.check or all(installed_ok(n) for n in names):
        bad = [n for n in names if not installed_ok(n)]
        for name in names:
            print(f"{'ok     ' if name not in bad else 'MISSING'}  {ASSETS[name][0]}")
        sys.exit(1 if bad else 0)

    names = [n for n in names if not installed_ok(n)]
    if args.src:
        install_from(args.src, names)
        return

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        if not fetch_public(dest, names) and not fetch_with_gh(dest, names):
            token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
            if not token:
                why = ("`gh release download` failed (see its message above: not signed in, network, disk space?)"
                       if shutil.which("gh") else "the GitHub CLI is not installed")
                sys.exit(
                    f"Could not download: the public download failed and {why}. Check the network, or run `gh auth login`, or set GITHUB_TOKEN.\n"
                    "The full download needs about 1.7 GB free in the temp folder plus 1.7 GB under app/models.\n"
                    f"Alternatively download {', '.join(names)} from\n"
                    f"  https://github.com/{REPO}/releases/tag/{TAG}\n"
                    "and run: python scripts/download_models.py --from <download folder>"
                )
            fetch_with_token(dest, token, names)
        install_from(dest, names)


if __name__ == "__main__":
    main()
