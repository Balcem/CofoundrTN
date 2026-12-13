"""Download external data sources (run on your own machine).

* Official Tunisian regulatory PDFs listed in regulatory_manifest.csv
* KKBox churn dataset (WSDM Cup 2018) through the Kaggle API (v2 files only)

Usage:
    python -m cofoundr.data.download docs
    python -m cofoundr.data.download kkbox      # requires ~/.kaggle/kaggle.json and joining the competition
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import httpx

from cofoundr.config import get_settings

MANIFEST = Path(__file__).with_name("regulatory_manifest.csv")
KKBOX_FILES = ["train_v2.csv.7z", "transactions_v2.csv.7z", "members_v3.csv.7z", "user_logs_v2.csv.7z"]


def download_docs() -> None:
    out = get_settings().docs_dir / "regulatory"
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    ok = 0
    with httpx.Client(follow_redirects=True, timeout=60, headers={"User-Agent": "Mozilla/5.0 CofoundrTN"}) as client:
        for row in rows:
            path = out / row["filename"]
            if not path.exists():
                try:
                    r = client.get(row["source_url"])
                    r.raise_for_status()
                    if not r.content[:5] == b"%PDF-":
                        raise ValueError("response is not a PDF")
                    path.write_bytes(r.content)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [skip] {row['doc_id']}: {exc}")
                    continue
            row["date_retrieved"] = date.today().isoformat()
            row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            ok += 1
            print(f"  [ok]   {row['doc_id']}")
    present = [r for r in rows if (out / r["filename"]).exists()]
    if present:
        with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(present[0]))
            w.writeheader()
            w.writerows(present)
    print(f"{ok}/{len(rows)} regulatory documents available in {out}")
    print("Tip: if a site blocks the download, open the URL in a browser and save the PDF with the expected filename.")


def download_kkbox() -> None:
    out = get_settings().data_dir / "kkbox"
    out.mkdir(parents=True, exist_ok=True)
    if shutil.which("kaggle") is None:
        sys.exit("Install the Kaggle CLI (pip install kaggle) and put your API token in ~/.kaggle/kaggle.json")
    for fname in KKBOX_FILES:
        if (out / fname.replace(".7z", "")).exists():
            print(f"  [ok] {fname} already extracted")
            continue
        subprocess.run(["kaggle", "competitions", "download", "-c", "kkbox-churn-prediction-challenge", "-f", fname, "-p", str(out)], check=True)
        archive = out / fname
        if not archive.exists() and (out / (fname + ".zip")).exists():
            shutil.unpack_archive(str(out / (fname + ".zip")), str(out))
        try:
            import py7zr
            with py7zr.SevenZipFile(archive, "r") as z:
                z.extractall(out)
        except ImportError:
            sys.exit("pip install py7zr to extract the .7z archives")
    print(f"KKBox v2 files available in {out}. The data must not be committed or redistributed (competition rules).")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["docs", "kkbox", "all"])
    a = p.parse_args()
    if a.what in ("docs", "all"):
        download_docs()
    if a.what in ("kkbox", "all"):
        download_kkbox()


if __name__ == "__main__":
    main()
