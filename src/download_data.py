"""Download and unzip the CISS CSV files for 2017-2024 into data/ciss/<year>/."""
import shutil
import urllib.request
import zipfile
from pathlib import Path

CISS = Path(__file__).resolve().parents[1] / "data" / "ciss"
URL = "https://static.nhtsa.gov/nhtsa/downloads/CISS/{y}/CISS_{y}_CSV_files.zip"


def main():
    CISS.mkdir(parents=True, exist_ok=True)
    for y in range(2017, 2025):
        archive, folder = CISS / f"{y}.zip", CISS / str(y)
        if not archive.exists():
            print("downloading", y, flush=True)
            request = urllib.request.Request(URL.format(y=y), headers={"User-Agent": "project-setup"})
            with urllib.request.urlopen(request, timeout=300) as response, open(archive.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(response, f)
            archive.with_suffix(".part").replace(archive)
        if not list(folder.rglob("GV.csv")):
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder)
        print(y, "ready", flush=True)


if __name__ == "__main__":
    main()
