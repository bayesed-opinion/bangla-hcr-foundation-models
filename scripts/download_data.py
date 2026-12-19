"""Download the raw datasets used in this study into data/raw/<name>/.

Usage:
    python scripts/download_data.py banglalekha aibangla      # Mendeley (direct, checksummed)
    python scripts/download_data.py ekush                     # Google Drive (via gdown)

Sources and licences
- BanglaLekha-Isolated v2, Mendeley Data, DOI 10.17632/hf6sf8zrkc.2, CC BY 4.0
- AIBangla v1 (basic characters), Mendeley Data, DOI 10.17632/hf2tt9kxkn.1, CC BY 4.0
- Ekush, https://rabby.dev/ekush/ (Google Drive), annotations CC BY-NC-SA 4.0

Archives are only downloaded and verified here; extraction is done by
scripts/extract_data.py so that this step has no side effects on the data folders.
"""
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MAX_ATTEMPTS = 20

MENDELEY = {
    "banglalekha": {
        "file": "BanglaLekha-Isolated.zip",
        "url": "https://data.mendeley.com/public-files/datasets/hf6sf8zrkc/files/"
               "ffe73a3a-5999-4ad2-970f-3e14c141cdb1/file_downloaded",
        "size": 197085712,
        "sha256": "df8a78b7a9eaf33ff776b12094a887229b9c3064b8c9600e9c63c2a12a1cf32a",
    },
    "aibangla": {
        "file": "basic_characters.zip",
        "url": "https://data.mendeley.com/public-files/datasets/hf2tt9kxkn/files/"
               "3d0e25ff-decd-45c1-b94f-b22059f9d66e/file_downloaded",
        "size": 1033677652,
        "sha256": "25406cac5c984e681b74cadd4a07a3dcd008f51d9d4d3855e998e185189b8d78",
    },
}

# Ekush: the "Download Full Ekush Dataset" (JPEG images + metaData_img.csv) folder linked
# from https://rabby.dev/ekush/ (tab "Download Image"). The other Drive folder on that
# page (1kYt4a2o...) is MatriVasha, a separate compound-character dataset.
EKUSH_FOLDER = "https://drive.google.com/drive/folders/1QRCpFwX4mc2EPlKUD-3MHwNSJYqQh_1J"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_mendeley(name: str) -> None:
    spec = MENDELEY[name]
    out_dir = RAW / name
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / spec["file"]
    if dest.exists() and dest.stat().st_size == spec["size"] and sha256(dest) == spec["sha256"]:
        print(f"[{name}] already downloaded and verified: {dest}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[{name}] downloading {spec['size'] / 1e6:.0f} MB -> {dest}", flush=True)
    # Large Mendeley downloads can stall mid-stream, so resume with HTTP Range requests.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        done = tmp.stat().st_size if tmp.exists() else 0
        if done >= spec["size"]:
            break
        headers = {"User-Agent": "dataset-downloader/1.0"}
        if done:
            headers["Range"] = f"bytes={done}-"
        try:
            req = urllib.request.Request(spec["url"], headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                if done and r.status != 206:  # server ignored Range: start over
                    print(f"[{name}] server does not support resume; restarting", flush=True)
                    done = 0
                mode = "ab" if done else "wb"
                with open(tmp, mode) as f:
                    last = -1
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        pct = int(100 * done / spec["size"])
                        if pct // 10 != last:
                            last = pct // 10
                            print(f"[{name}] {pct}%", flush=True)
        except (TimeoutError, OSError) as e:
            print(f"[{name}] attempt {attempt} interrupted at {done / 1e6:.0f} MB: {e!r}; resuming",
                  flush=True)
            time.sleep(min(5 * attempt, 30))
    if not tmp.exists() or tmp.stat().st_size != spec["size"]:
        raise RuntimeError(f"[{name}] size mismatch: {tmp.stat().st_size} != {spec['size']}")
    digest = sha256(tmp)
    if digest != spec["sha256"]:
        raise RuntimeError(f"[{name}] sha256 mismatch: {digest}")
    tmp.replace(dest)
    print(f"[{name}] OK (sha256 verified)")


def download_ekush() -> None:
    import gdown

    out_dir = RAW / "ekush"
    out_dir.mkdir(parents=True, exist_ok=True)
    gdown.download_folder(EKUSH_FOLDER, output=str(out_dir), quiet=False, resume=True)
    print(f"[ekush] files: {sorted(p.name for p in out_dir.rglob('*') if p.is_file())}")


if __name__ == "__main__":
    targets = sys.argv[1:] or ["banglalekha", "aibangla", "ekush"]
    for t in targets:
        if t in MENDELEY:
            download_mendeley(t)
        elif t == "ekush":
            download_ekush()
        else:
            sys.exit(f"unknown dataset: {t}")
