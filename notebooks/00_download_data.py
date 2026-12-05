"""Step 0 - Download the two open (CC0) datasets and verify their integrity.

Security design:
  * Downloads ONLY from fixed HTTPS URLs written below (no user-supplied URLs).
  * Verifies each file's SHA-256 checksum; a file that does not match is deleted
    and the script stops -> a tampered or corrupted file is never analysed.
  * Japan (NAGALA): Dryad blocks automated downloads, so download it in a browser
    and place it in data/raw/; this script then verifies its checksum.

Sources
  China: Chen Y et al. BMJ Open 2018;8:e021768. Dryad doi:10.5061/dryad.ft8750v
         (identical copy on Zenodo record 4997196, used here because Dryad blocks scripts)
  Japan: Okamura T et al. Int J Obes 2019. Dryad doi:10.5061/dryad.8q0p192
"""
from pathlib import Path
import hashlib
import urllib.request

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

FILES = {
    "china_rich_healthcare_2018.xlsx": {
        "url": "https://zenodo.org/api/records/4997196/files/RC%20Health%20Care%20Data-20180820.xlsx/content",
        "sha256": "ffd341a1a91ac65585b9fba70847a2681f5671a6035d9cfbf92e50795d74fbf6",
    },
    "japan_nagala_2018.xlsx": {
        "url": None,   # manual: https://datadryad.org/dataset/doi:10.5061/dryad.8q0p192
        "manual": "Download 'Data set Int J Obesity.xlsx' from "
                  "https://datadryad.org/dataset/doi:10.5061/dryad.8q0p192 and save it as "
                  "data/raw/japan_nagala_2018.xlsx",
        "sha256": "671359aea2019c848f969395f88e57f888eaba8463ea0351bcda8f1c947f5523",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


for name, spec in FILES.items():
    dest = RAW / name
    if not dest.exists():
        if spec["url"] is None:
            print(f"[MANUAL] {spec['manual']}")
            continue
        if not spec["url"].startswith("https://"):
            raise ValueError("Only HTTPS downloads are allowed")
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(spec["url"], dest)  # nosec B310 - fixed HTTPS URL, checksum-verified below
    digest = sha256(dest)
    if digest != spec["sha256"]:
        dest.unlink()
        raise ValueError(f"Checksum mismatch for {name}: file deleted. Expected {spec['sha256']}, got {digest}")
    print(f"[OK] {name} verified (SHA-256 matches)")
