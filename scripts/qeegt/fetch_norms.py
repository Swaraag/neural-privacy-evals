"""Fetch the Cuban normative EEG (.NRM) binaries from the upstream qEEGt toolbox.

The .NRM files are GPLv3 data belonging to CCC-members/QEEGT-Toolbox and are
deliberately NOT tracked in this repository. This script downloads the four
files the decoder needs into a gitignored local cache.

Upstream: https://github.com/CCC-members/QEEGT-Toolbox
Pinned commit: a455723e892936abb18a2e2abeaa51c31ac3b402  (pinned 2026-07-24;
upstream commit dated 2024-04-15)

Usage:
    python scripts/qeegt/fetch_norms.py [--force] [--print-hashes]

Files land in data/qeegt_norms/ (gitignored via the blanket data/ rule).

Idempotent: a cached file that matches its expected byte size and SHA256 is
left alone. Anything else is re-downloaded and re-validated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

# Upstream repo, pinned so the bytes we validate against never move under us.
UPSTREAM_REPO = "CCC-members/QEEGT-Toolbox"
PINNED_COMMIT = "a455723e892936abb18a2e2abeaa51c31ac3b402"  # pinned 2026-07-24
UPSTREAM_SUBDIR = "EEGnorms"

# Anchor the cache to the repo root, not to this file's directory: the binaries
# must land somewhere gitignored, and tying them to __file__ means relocating
# this script silently relocates the cache into a tracked directory.
# scripts/qeegt/fetch_norms.py -> parents[2] == repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "qeegt_norms"
MANIFEST_PATH = CACHE_DIR / "manifest.json"

# Expected byte sizes, from the upstream tree listing at PINNED_COMMIT.
SIZE_BB = 661_136
SIZE_NB = 708_510

NORM_FILES = {
    "A_AVR_PG_BB_.NRM": SIZE_BB,
    "B_AVR_PG_BB_.NRM": SIZE_BB,
    "A_AVR_PG_NB_.NRM": SIZE_NB,
    "B_AVR_PG_NB_.NRM": SIZE_NB,
}

# SHA256 of each file at PINNED_COMMIT. Verified on every download and on every
# subsequent run against the cached copy.
EXPECTED_SHA256 = {
    "A_AVR_PG_BB_.NRM": "88313aed41983845800ca793ea1bffb6e7ee335fddf06841b33062c5d8c30f33",
    "B_AVR_PG_BB_.NRM": "67d4ea039bf4f39ba791e9c951ccf581f2c43bfce14fc92293c77080d49318cb",
    "A_AVR_PG_NB_.NRM": "44e48281fd12ef52eb00f604b4214e0c188914ab68eb41659549cc1e2831910b",
    "B_AVR_PG_NB_.NRM": "e59b925f9fe2c66ee00dd3bc059757907d86cd7e66af4fce56011ebf6d0553bd",
}


def raw_url(name: str) -> str:
    return (
        f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/"
        f"{PINNED_COMMIT}/{UPSTREAM_SUBDIR}/{name}"
    )


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def expected_hash(name: str, manifest: dict) -> str | None:
    """Hardcoded hash wins; otherwise fall back to whatever we recorded before."""
    pinned = EXPECTED_SHA256.get(name)
    if pinned and pinned != "REPLACE_ME":
        return pinned
    return (manifest.get(name) or {}).get("sha256")


def cached_is_valid(name: str, path: Path, manifest: dict) -> tuple[bool, str]:
    if not path.exists():
        return False, "not cached"
    actual_size = path.stat().st_size
    if actual_size != NORM_FILES[name]:
        return False, f"size {actual_size} != expected {NORM_FILES[name]}"
    want = expected_hash(name, manifest)
    if want is None:
        return False, "no recorded sha256"
    got = sha256_of(path)
    if got != want:
        return False, f"sha256 {got[:16]}… != expected {want[:16]}…"
    return True, "ok"


def download(name: str, path: Path) -> bytes:
    url = raw_url(name)
    print(f"  downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as resp:
        data = resp.read()
    expected_size = NORM_FILES[name]
    if len(data) != expected_size:
        raise RuntimeError(
            f"{name}: downloaded {len(data)} bytes, expected {expected_size}"
        )
    path.write_bytes(data)
    return data


def fetch_all(force: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    manifest.setdefault("_pinned_commit", PINNED_COMMIT)
    if manifest.get("_pinned_commit") != PINNED_COMMIT:
        print("pinned commit changed since last fetch; re-downloading everything")
        force = True
        manifest = {"_pinned_commit": PINNED_COMMIT}

    for name, size in NORM_FILES.items():
        path = CACHE_DIR / name
        if not force:
            ok, why = cached_is_valid(name, path, manifest)
            if ok:
                print(f"[cached] {name} ({size} bytes)")
                continue
            print(f"[fetch ] {name} ({why})")
        else:
            print(f"[fetch ] {name} (--force)")

        download(name, path)
        digest = sha256_of(path)
        pinned = EXPECTED_SHA256.get(name)
        if pinned and pinned != "REPLACE_ME" and digest != pinned:
            path.unlink()
            raise RuntimeError(
                f"{name}: sha256 mismatch after download.\n"
                f"  expected {pinned}\n  got      {digest}"
            )
        manifest[name] = {"sha256": digest, "size": path.stat().st_size}
        print(f"         ok, {path.stat().st_size} bytes, sha256 {digest}")

    save_manifest(manifest)
    return manifest


def norm_path(name: str) -> Path:
    """Resolve a norm filename to its cached path, erroring if it isn't fetched."""
    path = CACHE_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{name} not found in {CACHE_DIR}. "
            f"Run: python scripts/qeegt/fetch_norms.py to fetch the norm files."
        )
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    ap.add_argument(
        "--print-hashes",
        action="store_true",
        help="print a EXPECTED_SHA256 block to paste back into this file",
    )
    args = ap.parse_args()

    print(f"cache dir: {CACHE_DIR}")
    print(f"pinned commit: {PINNED_COMMIT}\n")
    manifest = fetch_all(force=args.force)

    if args.print_hashes:
        print("\nEXPECTED_SHA256 = {")
        for name in NORM_FILES:
            print(f'    "{name}": "{manifest[name]["sha256"]}",')
        print("}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
