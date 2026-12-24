"""Prepare a new numerical checkout from the pinned handoff. Does not launch workers."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

ORIGINAL = "f4205038278f4cc09f0f56d0c831867af8f9bb72f00727c46cf07c5675824886"
CANDIDATE = "3f51864bac214a30cee51dbd1daf51c28ce6006d18cf8b2b6d6fd00d6415b2cb"
CHANGES = {
    "src/mirage/__init__.py",
    "src/mirage/native/extra.h",
    "src/mirage/native/exchange.h",
}


def prepare(old_zip: Path, revised_zip: Path, parent: Path, previous: Path) -> dict:
    if parent.exists() or parent.is_symlink():
        raise FileExistsError("Refusing to replace an existing directory")
    parent = parent.resolve()
    if parent.is_relative_to(previous.resolve()):
        raise ValueError("Use a separate sibling for the new campaign")
    manifest = {}
    with (previous / "run.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old_protocol = (previous / "protocol.json").read_bytes()
        old_hash = hashlib.sha256(old_protocol).hexdigest()
        if (
            old_hash != (previous / "protocol.sha256").read_text().strip()
            or json.loads(old_protocol)["engine"]
            != "5eb8ea3b4bb462b50d39bd2c29aaa2afce41044d80239219dbb7d699cc2eaf7c"
        ):
            raise ValueError("Unexpected previous campaign")
        for archive, pin in [(old_zip, ORIGINAL), (revised_zip, CANDIDATE)]:
            if hashlib.sha256(archive.read_bytes()).hexdigest() != pin:
                raise ValueError("Unexpected numerical handoff")
        with ZipFile(old_zip) as old, ZipFile(revised_zip) as new:
            files = set(old.namelist())
            if len(files) != 29 or files != set(new.namelist()):
                raise ValueError("Handoff inventory")
            if {n for n in files if old.read(n) != new.read(n)} != CHANGES:
                raise ValueError("Unexpected numerical change")
            with tempfile.TemporaryDirectory(dir=parent.parent) as name:
                staging = Path(name) / "candidate"
                for member in sorted(files):
                    path = staging / "source" / member
                    path.parent.mkdir(exist_ok=True, parents=True)
                    data = new.read(member)
                    path.write_bytes(data)
                    manifest[member] = hashlib.sha256(data).hexdigest()
                receipt = dict(
                    previous_protocol=old_hash, numerical_zip=CANDIDATE, files=manifest
                )
                (staging / "handoff.json").write_text(
                    json.dumps(receipt, indent=2) + "\n"
                )
                staging.rename(parent)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original_zip", "new_zip", "destination", "old_campaign"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(
        "Verified",
        len(
            prepare(
                args.original_zip, args.new_zip, args.destination, args.old_campaign
            )["files"]
        ),
        "files",
    )
