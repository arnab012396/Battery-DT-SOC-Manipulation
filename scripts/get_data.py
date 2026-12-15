"""Download (or verify) the data used in the study.

NASA PCoE Randomized Battery Usage archives 2 and 3 (Blocks A-D) -> data/raw/nasa, MD5 from the Zenodo record.
Panasonic 18650PF drive-cycle data (Block E, external validation) -> data/raw/panasonic, from a GitHub mirror of
the Mendeley record (doi 10.17632/wykht8y7tg.1, CC BY 4.0) pinned to one commit and checked file by file
against configs/panasonic_manifest.json (SHA-256).

    python scripts/get_data.py                          # NASA: download archives 2 and 3, verify, extract
    python scripts/get_data.py --local DIR              # NASA: use archives you downloaded manually into DIR
    python scripts/get_data.py --panasonic              # Panasonic: git clone the pinned mirror (needs git)
    python scripts/get_data.py --panasonic-local DIR    # Panasonic: verify and copy a folder you downloaded
    python scripts/get_data.py --skip-nasa --panasonic  # Panasonic only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "nasa_zenodo_manifest.json"
REQUIRED = (2, 3)
PAN_MANIFEST = ROOT / "configs" / "panasonic_manifest.json"



def safe_extract_zip(archive: zipfile.ZipFile, destination: Path) -> None:
    """Reject path-traversal members before extracting a downloaded archive."""
    root = destination.resolve()
    for member in archive.infolist():
        name = member.filename.replace("\\", "/")
        posix = PurePosixPath(name)
        windows = PureWindowsPath(member.filename)
        if posix.is_absolute() or windows.is_absolute() or windows.drive:
            raise ValueError(f"unsafe absolute path in archive: {member.filename}")
        if any(part == ".." for part in posix.parts):
            raise ValueError(f"unsafe parent traversal in archive: {member.filename}")
        target = (root / Path(*posix.parts)).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"archive member escapes extraction directory: {member.filename}")
    archive.extractall(root)

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="folder that already contains the downloaded .zip archives")
    ap.add_argument("--panasonic", action="store_true", help="also fetch the Panasonic 18650PF data (Block E)")
    ap.add_argument("--panasonic-local", help="folder holding the Panasonic 18650PF data you downloaded")
    ap.add_argument("--skip-nasa", action="store_true")
    a = ap.parse_args()
    if a.panasonic or a.panasonic_local:
        get_panasonic(a.panasonic_local)
    if a.skip_nasa:
        return
    archives = json.loads(MANIFEST.read_text())["archives"]
    dl = ROOT / "data" / "downloads"; dl.mkdir(parents=True, exist_ok=True)
    raw = ROOT / "data" / "raw" / "nasa"; raw.mkdir(parents=True, exist_ok=True)
    for n in REQUIRED:
        item = archives[n - 1]
        src = Path(a.local) / item["name"] if a.local else dl / item["name"]
        if not src.exists():
            print("downloading", item["name"])
            urllib.request.urlretrieve(item["url"], src)
        got = md5(src)
        if got != item["md5"]:
            raise SystemExit(f"MD5 mismatch for {item['name']}: {got} != {item['md5']}")
        print("MD5 OK", item["name"])
        with zipfile.ZipFile(src) as z:
            safe_extract_zip(z, raw)
    print("extracted to", raw)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get_panasonic(local: str | None):
    man = json.loads(PAN_MANIFEST.read_text())
    dest = ROOT / "data" / "raw" / "panasonic"
    if local:
        src = Path(local)
    elif (dest / ".git").exists() or any(dest.rglob("*.mat")) if dest.exists() else False:
        src = dest
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", man["mirror"], str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", man["mirror_commit"]], check=True)
        src = dest
    bad = [rel for rel, h in man["sha256"].items() if not (src / rel).exists() or sha256(src / rel) != h]
    if bad:
        raise SystemExit(f"Panasonic data: {len(bad)} of {man['n_files']} files missing or changed, e.g. {bad[:3]}")
    if src.resolve() != dest.resolve():
        for rel in man["sha256"]:
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, dest / rel)
    print(f"Panasonic 18650PF: {man['n_files']} files verified (SHA-256) in {dest}")


if __name__ == "__main__":
    main()
