"""Python 3.11+ ile veri arşivlerini aç ve proje dosyalarını doğrula."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVES = ROOT / "arsiv"
FILES = json.loads((ROOT / "dosyalar.json").read_text(encoding="utf8"))


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 uyuşmuyor: {path}")


def restore():
    for name, expected in sorted(FILES.items()):
        target = ROOT / name
        if target.exists() or not name.startswith("veri/"):
            verify(target, expected)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".part")
        print(name, flush=True)
        if name == "veri/openmrg/OpenMRG.zip":
            shutil.copyfile(ARCHIVES / "OpenMRG.zip", temp)
        else:
            if name.startswith("veri/openmrg/"):
                archive = ROOT / "veri/openmrg/OpenMRG.zip"
                member = name.removeprefix("veri/openmrg/")
            else:
                archive = ARCHIVES / (target.stem + ".zip" if "/rad_nc/" in name else "istasyon.zip")
                member = name
            with zipfile.ZipFile(archive) as z, z.open(member) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
        verify(temp, expected)
        temp.rename(target)
    print(f"{len(FILES)} dosya doğrulandı.")


if __name__ == "__main__":
    restore()

