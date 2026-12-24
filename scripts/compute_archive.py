"""Create a deterministic, self-contained numerical source handoff, without personal data or upstream files."""

from pathlib import Path
import hashlib
import sys
import zipfile


def create(path: Path):
    root = Path(__file__).resolve().parents[1]
    files = [root / x for x in ("scripts/compute.py", "scripts/qualify.py", "LICENSE")]
    files.extend(
        x
        for x in (root / "src/mirage").glob("*.py")
        if x.stem not in ("history", "explorer", "manuscript", "cli", "__main__")
    )
    files.extend(
        x
        for x in (root / "src/mirage/native").iterdir()
        if x.suffix in (".cpp", ".h", ".inc")
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for file in sorted(files):
            b = file.read_bytes()
            if any(token in b for token in [b"/Users/", b"/Volumes/", b"/private/"]):
                raise ValueError("machine path")
            info = zipfile.ZipInfo(file.relative_to(root).as_posix())
            z.writestr(info, b, compress_type=zipfile.ZIP_DEFLATED)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)


if __name__ == "__main__":
    create(Path(sys.argv[1]))
