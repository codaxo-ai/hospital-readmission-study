"""Download the UCI zip, check its SHA-256, unzip the two CSV files."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
# SHA-256 of the zip as first downloaded on 2026-12-07.
SHA256 = "f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a"
ZIP_NAME = "diabetes-130-us-hospitals-1999-2008.zip"
FILES = ("IDS_mapping.csv", "diabetic_data.csv")


class FetchError(RuntimeError):
    """The download failed or the file is not the one we expect."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(raw_dir: Path, url: str = URL, expected: str = SHA256) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / ZIP_NAME
    if archive.exists():
        print(f"already downloaded: {archive}")
    else:
        part = archive.with_name(archive.name + ".part")
        print(f"downloading {url}")
        try:
            with urllib.request.urlopen(url, timeout=120) as response, open(part, "wb") as out:
                shutil.copyfileobj(response, out)
        except OSError as exc:
            part.unlink(missing_ok=True)
            raise FetchError(f"download failed: {exc}") from exc
        part.replace(archive)
    actual = sha256_file(archive)
    if actual != expected:
        raise FetchError(
            f"SHA-256 mismatch for {archive}: expected {expected}, got {actual}. "
            "The file is not the one this analysis was run on; delete it and run fetch again, "
            "or check the source page."
        )
    print(f"sha256 ok: {actual}")
    with zipfile.ZipFile(archive) as zf:
        for name in FILES:  # extract known names only
            (raw_dir / name).write_bytes(zf.read(name))
            print(f"extracted {raw_dir / name}")
    return raw_dir
