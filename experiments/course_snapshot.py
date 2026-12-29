"""Use the same published course traces in Git checkouts and unpacked releases."""
from pathlib import Path
import subprocess
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
COURSE = "f18e3dc655a9f3bcf7a28392bcd1d01ba80499f8:output/course_final/"


def revision():
    if (ROOT / ".git").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    # The manifest also contains per-source hashes, including local changes.
    stamp = ROOT / "REVISION.txt"
    return stamp.read_text(encoding="utf-8").strip() if stamp.exists() else "source snapshot"


def read_course(name):
    if (ROOT / ".git").exists():
        return subprocess.check_output(["git", "show", COURSE + name], cwd=ROOT)
    course = ROOT / "output" / "course_final"
    if name.startswith("raw/") and (course / "原始轨迹与场景.zip").is_file():
        with ZipFile(course / "原始轨迹与场景.zip") as z:
            return z.read(name[4:])
    return (course / name).read_bytes()
