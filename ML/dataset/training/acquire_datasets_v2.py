"""Download and safely extract selected, CC BY 4.0 Mendeley candidates for pretrain_v2.

Original archives are retained. This utility never writes to existing source folders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "ML" / "dataset" / "raw_additional"
DATASETS = {
    "cotton_sar_cld_2024": {
        "id": "b3jy2p6k8w", "version": 2, "doi": "10.17632/b3jy2p6k8w.2",
        "license": "CC BY 4.0", "sha256": "9cb2cca0669f7ff17cd65d16776296eb19dddb13073094d4da2693ca5530189c",
        "bytes": 1568238230,
    },
    "rice_leaf_bacterial_fungal_2023": {
        "id": "hx6f852hw4", "version": 2, "doi": "10.17632/hx6f852hw4.2",
        "license": "CC BY 4.0", "sha256": "6f6ad527bf28abb2bc3de7ab1752904516089b371427686aae55e9452c248146",
        "bytes": 3680826833,
    },
    "riceleafbd_2025": {
        "id": "kx9rx8p2mz", "version": 1, "doi": "10.17632/kx9rx8p2mz.1",
        "license": "CC BY 4.0", "sha256": "056074fe36d8a82fbad5811a8f8eb2f98500a3102201c1e2f0910bb574766f34",
        "bytes": 497854830,
    },
    "rice_false_smut_2020": {
        "id": "gpsft4c2zy", "version": 1, "doi": "10.17632/gpsft4c2zy.1",
        "license": "CC BY 4.0", "sha256": "769a2bec369d734c81711a92a7885cbfa847099ac0b41f1af1bcb5621e4e1e27",
        "bytes": 51323928,
    },
    "corn_leaf_disease_collection_2025": {
        "id": "w56xxnykcc", "version": 1, "doi": "10.17632/w56xxnykcc.1",
        "license": "CC BY 4.0", "sha256": "28a63fbef470d9a296ba1feff1e24b136525b95d8107057895d1c8619f8617e4",
        "bytes": 238512954,
    },
    "maize_multiformat_2026": {
        "id": "sb4wwjs8bz", "version": 1, "doi": "10.17632/sb4wwjs8bz.1",
        "license": "CC BY 4.0", "sha256": "5bde8a33eb390434507e00366eb3847285798714bc07675c16da0d9a0465c1c0",
        "bytes": 3110426444,
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    if destination.exists() and any(destination.iterdir()):
        print(f"Reusing existing extracted tree without rewriting: {destination}", flush=True)
        return
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            member = PurePosixPath(info.filename)
            if member.is_absolute() or ".." in member.parts or "\\" in info.filename:
                raise ValueError(f"Unsafe archive path: {info.filename!r}")
            target = (destination / Path(*member.parts)).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Archive path escapes destination: {info.filename!r}")
            unix_mode = info.external_attr >> 16
            if (unix_mode & 0o170000) == 0o120000:
                raise ValueError(f"Refusing archive symlink: {info.filename!r}")
        zf.extractall(destination)

def safe_extract_7z(archive: Path, destination: Path) -> None:
    import py7zr
    if destination.exists() and any(destination.iterdir()):
        print(f"Reusing existing extracted tree without rewriting: {destination}", flush=True)
        return
    destination.mkdir(parents=True, exist_ok=True)
    root=destination.resolve()
    with py7zr.SevenZipFile(archive, mode="r") as zf:
        for name in zf.getnames():
            member=PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts or "\\" in name:
                raise ValueError(f"Unsafe 7z path: {name!r}")
            target=(destination/Path(*member.parts)).resolve()
            if target!=root and root not in target.parents:
                raise ValueError(f"7z path escapes destination: {name!r}")
        zf.extractall(path=destination)

def extract_nested_originals(name: str, extracted: Path, base: Path) -> None:
    if name == "cotton_sar_cld_2024":
        nested=next(extracted.rglob("Original Dataset.zip"),None)
        if nested is None: raise FileNotFoundError("SAR Original Dataset.zip missing")
        safe_extract(nested,base/"original_images")
    elif name == "rice_leaf_bacterial_fungal_2023":
        nested=next(extracted.rglob("Original Images.zip"),None)
        if nested is None: raise FileNotFoundError("Rice Original Images.zip missing")
        safe_extract(nested,base/"original_images")
    elif name == "riceleafbd_2025":
        nested=next(extracted.rglob("Original Images.zip"),None)
        if nested is None: raise FileNotFoundError("RiceLeafBD Original Images.zip missing")
        safe_extract(nested,base/"original_images")
    elif name == "rice_false_smut_2020":
        nested=next(extracted.rglob("*.7z"),None)
        if nested is None: raise FileNotFoundError("Rice False Smut original .7z missing")
        safe_extract_7z(nested,base/"original_images")


def acquire(name: str, extract: bool) -> dict:
    item = DATASETS[name]
    base = RAW / name
    base.mkdir(parents=True, exist_ok=True)
    archive = base / f"{item['id']}-{item['version']}.zip"
    if not archive.exists():
        # Request a fresh Mendeley redirect; the cached S3 URL from its metadata API is unsigned.
        url = f"https://data.mendeley.com/public-api/zip/{item['id']}/download/{item['version']}"
        partial = archive.with_suffix(".zip.part")
        request = urllib.request.Request(url, headers={"User-Agent": "AgriGuard-pretrain-v2-audit/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as stream:
            total = int(response.headers.get("Content-Length", "0"))
            got = 0
            while chunk := response.read(4 * 1024 * 1024):
                stream.write(chunk)
                got += len(chunk)
                if got and (got % (128 * 1024 * 1024) < len(chunk) or (total and got == total)):
                    print(f"{name}: {got}/{total or '?'} bytes", flush=True)
        if partial.stat().st_size != item["bytes"]:
            raise IOError(f"Size mismatch for {archive.name}: {partial.stat().st_size} != {item['bytes']}")
        actual = sha256(partial)
        if actual != item["sha256"]:
            raise IOError(f"SHA-256 mismatch for {archive.name}: {actual}")
        os.replace(partial, archive)
    actual = sha256(archive)
    if archive.stat().st_size != item["bytes"] or actual != item["sha256"]:
        raise IOError(f"Existing archive failed verification: {archive}")
    extracted = base / "extracted"
    if extract:
        safe_extract(archive, extracted)
        extract_nested_originals(name,extracted,base)
    return {"name": name, "doi": item["doi"], "license": item["license"], "archive": str(archive),
            "bytes": archive.stat().st_size, "sha256": actual,
            "extracted": str(extracted) if extract else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=sorted(DATASETS))
    parser.add_argument("--no-extract", action="store_true", help="Verify downloads without extracting them")
    args = parser.parse_args()
    results = []
    for name in args.datasets:
        print(f"Acquiring {name}", flush=True)
        results.append(acquire(name, not args.no_extract))
    output = RAW / "pretrain_v2_acquisition_manifest.json"
    prior = {}
    if output.exists():
        prior = {row["name"]: row for row in json.loads(output.read_text(encoding="utf-8"))}
    prior.update({row["name"]: row for row in results})
    output.write_text(json.dumps(list(prior.values()), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"acquired": len(results), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
