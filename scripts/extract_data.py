"""Safely extract the downloaded archives in data/raw/<name>/ into data/raw/<name>/extracted/.

Usage:
    python scripts/extract_data.py banglalekha aibangla ekush

The archives are third-party downloads, so every member path is checked to stay
inside the target folder (no absolute paths, no '..'), symlinks are skipped, and
nothing from the archives is ever executed or imported.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def safe_extract_zip(archive: Path, dest: Path) -> int:
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = info.filename
            # zip symlinks have the unix S_IFLNK bit in the high 16 bits of external_attr
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                print(f"  skip symlink: {name}")
                continue
            target = (dest / name).resolve()
            if not target.is_relative_to(dest):
                raise RuntimeError(f"unsafe path in {archive.name}: {name!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size == info.file_size:
                n += 1
                continue
            with zf.open(info) as src, open(target, "wb") as out:
                while chunk := src.read(1 << 20):
                    out.write(chunk)
            n += 1
    return n


def extract(name: str) -> None:
    folder = RAW / name
    archives = sorted(p for p in folder.rglob("*.zip") if "extracted" not in p.parts)
    if not archives:
        sys.exit(f"[{name}] no .zip archives in {folder}; run download_data.py first")
    for a in archives:
        print(f"[{name}] extracting {a.relative_to(ROOT)}")
        n = safe_extract_zip(a, folder / "extracted" / a.stem)
        print(f"[{name}]   {n} files")


if __name__ == "__main__":
    for t in sys.argv[1:] or ["banglalekha", "aibangla", "ekush"]:
        extract(t)
