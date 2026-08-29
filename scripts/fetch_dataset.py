"""Fetch the NASA SMAP/MSL Telemanom dataset into the layout VYOMA expects.

Downloads the published archive, records its size and SHA-256, inspects the zip
contents *before* extracting, and places every .npy under data/train or
data/test regardless of how the archive nests them. Also fetches
labeled_anomalies.csv, which ships with the telemanom GitHub repo rather than
with the data archive.

    python scripts/fetch_dataset.py              # download + extract
    python scripts/fetch_dataset.py --inspect    # list archive contents only

If a download fails this script reports the failure and exits non-zero. It never
substitutes generated data for the real dataset. Standard library only, so it
runs before dependencies are installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config  # noqa: E402

DATA_ZIP_URL = "https://s3-us-west-2.amazonaws.com/telemanom/data.zip"
LABELS_URL = (
    "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
)
KAGGLE_MIRROR = "patrickfleith/nasa-anomaly-detection-dataset-smap-msl"

ARCHIVE_PATH = config.DATA_DIR / "data.zip"
FETCH_REPORT = REPO_ROOT / "docs" / "fetch_report.json"

USER_AGENT = "vyoma-dataset-fetch/1.0"
CHUNK = 1 << 20


def _human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def download(url: str, destination: Path) -> dict[str, object]:
    """Stream a URL to disk, returning observed size and SHA-256."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    downloaded = 0

    print(f"  GET {url}")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            declared = response.headers.get("Content-Length")
            total = int(declared) if declared else None
            print(f"  status {response.status}, content-length {declared or 'unknown'}")
            temp = destination.with_suffix(destination.suffix + ".part")
            with temp.open("wb") as handle:
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    handle.write(block)
                    digest.update(block)
                    downloaded += len(block)
                    if total:
                        pct = 100.0 * downloaded / total
                        print(
                            f"\r  {_human(downloaded)} / {_human(total)} ({pct:5.1f}%)",
                            end="",
                            flush=True,
                        )
                    else:
                        print(f"\r  {_human(downloaded)}", end="", flush=True)
            print()
            temp.replace(destination)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"download failed for {url}: {exc}") from exc

    return {
        "url": url,
        "path": str(destination),
        "bytes": downloaded,
        "sha256": digest.hexdigest(),
    }


def inspect_archive(archive: Path) -> dict[str, object]:
    """Report what an archive contains without extracting anything."""
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
    npy = [m for m in members if m.filename.lower().endswith(".npy")]
    other = [m for m in members if not m.filename.lower().endswith(".npy") and not m.is_dir()]
    top_level = sorted({Path(m.filename).parts[0] for m in members if m.filename})

    print(f"  members        : {len(members)}")
    print(f"  .npy files     : {len(npy)}")
    print(f"  other files    : {len(other)}")
    print(f"  top-level dirs : {top_level}")
    print("  first few .npy paths:")
    for member in npy[:5]:
        print(f"    {member.filename}  ({_human(member.file_size)})")

    return {
        "members": len(members),
        "npy_files": len(npy),
        "other_files": len(other),
        "top_level": top_level,
        "uncompressed_bytes": sum(m.file_size for m in members),
    }


def _target_for(member_name: str) -> Path | None:
    """Map an archive path to data/train or data/test by its 'train'/'test' segment."""
    parts = [p for p in Path(member_name).parts if p not in (".", "/", "\\")]
    if not parts or not parts[-1].lower().endswith(".npy"):
        return None
    folders = {p.lower() for p in parts[:-1]}
    if "train" in folders:
        return config.TRAIN_DIR / parts[-1]
    if "test" in folders:
        return config.TEST_DIR / parts[-1]
    return None


def extract(archive: Path) -> dict[str, object]:
    """Flatten every .npy into data/train or data/test, ignoring extra nesting."""
    config.TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    config.TEST_DIR.mkdir(parents=True, exist_ok=True)

    written = {"train": 0, "test": 0}
    unplaced: list[str] = []

    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            if not member.filename.lower().endswith(".npy"):
                continue
            target = _target_for(member.filename)
            if target is None:
                unplaced.append(member.filename)
                continue
            with zf.open(member) as source, target.open("wb") as handle:
                shutil.copyfileobj(source, handle)
            written["train" if target.parent == config.TRAIN_DIR else "test"] += 1

    print(f"  extracted to data/train : {written['train']} files")
    print(f"  extracted to data/test  : {written['test']} files")
    if unplaced:
        print(f"  could not place {len(unplaced)} .npy files (no train/test segment):")
        for name in unplaced[:5]:
            print(f"    {name}")

    return {"written": written, "unplaced": unplaced}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inspect", action="store_true", help="inspect an already-downloaded archive only"
    )
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="fetch labeled_anomalies.csv only (it lives in the GitHub repo, not the archive)",
    )
    parser.add_argument(
        "--url",
        default=DATA_ZIP_URL,
        help="override the archive URL (for a mirror)",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="extract an archive already on disk instead of downloading",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="keep data/data.zip after extracting (default: keep)",
        default=True,
    )
    args = parser.parse_args()

    print("VYOMA dataset fetch")
    print(f"  archive target : {ARCHIVE_PATH}")
    print(f"  train dir      : {config.TRAIN_DIR}")
    print(f"  test dir       : {config.TEST_DIR}")

    report: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "primary_url": DATA_ZIP_URL,
        "kaggle_mirror": KAGGLE_MIRROR,
    }

    try:
        if args.labels_only:
            print("\nDownloading labeled_anomalies.csv")
            print("---------------------------------")
            report["labels"] = download(LABELS_URL, config.LABELED_ANOMALIES_CSV)
            print(f"  sha256 {report['labels']['sha256']}")
        elif args.inspect:
            archive = args.archive or ARCHIVE_PATH
            if not archive.is_file():
                print(f"\nno archive at {archive} to inspect")
                return 1
            print("\nArchive contents")
            print("----------------")
            report["archive"] = inspect_archive(archive)
        else:
            archive = args.archive
            if archive is None:
                archive = ARCHIVE_PATH
                print("\nDownloading telemetry archive")
                print("-----------------------------")
                report["download"] = download(args.url, archive)
                print(f"  sha256 {report['download']['sha256']}")
            elif not archive.is_file():
                raise RuntimeError(f"archive not found: {archive}")
            else:
                print(f"\nUsing archive already on disk: {archive}")
                report["archive_path"] = str(archive)

            print("\nArchive contents")
            print("----------------")
            report["archive"] = inspect_archive(archive)

            print("\nExtracting")
            print("----------")
            report["extract"] = extract(archive)

            if not config.LABELED_ANOMALIES_CSV.is_file():
                print("\nDownloading labeled_anomalies.csv")
                print("---------------------------------")
                report["labels"] = download(LABELS_URL, config.LABELED_ANOMALIES_CSV)
                print(f"  sha256 {report['labels']['sha256']}")
            else:
                print(f"\nlabeled_anomalies.csv already present: {config.LABELED_ANOMALIES_CSV}")

        report["status"] = "OK"
    except (RuntimeError, zipfile.BadZipFile) as exc:
        print(f"\nFAILED: {exc}")
        print(
            "\nIf the S3 URL is unreachable, the Kaggle mirror is:\n"
            f"  {KAGGLE_MIRROR}\n"
            "Download it manually and unzip so files land directly in data/train and data/test."
        )
        report["status"] = "FAILED"
        report["error"] = str(exc)
        FETCH_REPORT.parent.mkdir(parents=True, exist_ok=True)
        FETCH_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 1

    FETCH_REPORT.parent.mkdir(parents=True, exist_ok=True)
    FETCH_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport written: {FETCH_REPORT}")
    print("next: python scripts/verify_dataset.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
