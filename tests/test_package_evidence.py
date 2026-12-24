"""Exercise M19 with an isolated source archive and a separate receipt directory."""

import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import subprocess
import sys
from zipfile import ZipFile, ZipInfo

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "package_evidence.py"
spec = importlib.util.spec_from_file_location("package_evidence_test", SCRIPT)
packer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packer)


@pytest.fixture
def case(tmp_path):
    source = tmp_path / "source.zip"
    receipts = tmp_path / "receipts"
    (receipts / "study").mkdir(parents=True)
    (receipts / "study/receipt.json").write_text('{"observations":12}')
    (receipts / "README.md").write_text(
        "[Data](study/receipt.json) and [source](../MIRAGE/README.md#overview)."
    )
    with ZipFile(source, "w") as archive:
        archive.comment = b"ab" * 20
        archive.mkdir("MIRAGE")
        archive.writestr(
            "MIRAGE/README.md",
            """# Overview
[Guide](docs/main.md#measurements) and [second](docs/main.md#measurements-1)
[Data][table]
[table]: <docs/table 1.csv> "Summary"
<img src="art/figure.png" alt="chart"/>
[Open](https://example.net/#nothing)
[Raw](../evidence/README.md)
`[illustrative](missing.csv)`
~~~sh
[illustrative](missing.csv)
~~~
""",
        )
        archive.writestr(
            "MIRAGE/docs/main.md",
            """# Measurements
[CSV](table%201.csv) ![Chart](../art/figure.png)
## Measurements
[Here](#second-title) [back](../README.md#overview)
[custom](#named) [lines](../app.py#L1-L2)
<a id="named"></a>
Second title
============
""",
        )
        archive.writestr("MIRAGE/docs/table 1.csv", b"header\r\n1\r\n")
        executable = ZipInfo("MIRAGE/app.py")
        executable.external_attr = (stat.S_IFREG | 0o755) << 16
        archive.writestr(executable, b"#!/usr/bin/env python3\nprint(123)\n")
        archive.writestr("MIRAGE/art/figure.png", bytes(range(256)))
    return source, receipts, tmp_path / "deliver" / "bundle.zip"


def test_portable_roundtrip(case):
    source, receipts, output = case
    first = packer.package(*case)
    assert first["source_files"] == 5 and first["evidence_files"] == 2
    assert first["git_commit"] == "ab" * 20 and first["markdown_files"] == 3
    assert first["fragments"] == 7 and first["relative_links"] == 13
    assert first["source_zip_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    raw = output.read_bytes()
    observed = json.loads(subprocess.check_output([sys.executable, str(SCRIPT), *case]))
    assert first == observed and raw == output.read_bytes()
    with ZipFile(output) as zipped, ZipFile(source) as initial:
        for member in initial.infolist():
            if not member.is_dir():
                assert zipped.read(member.filename) == initial.read(member)
        assert zipped.getinfo("MIRAGE/app.py").external_attr >> 16 & 0o111
        assert (
            zipped.read("evidence/study/receipt.json")
            == (receipts / "study/receipt.json").read_bytes()
        )
        assert json.loads(zipped.read("PACKAGE.json")) == first
        assert zipped.comment == initial.comment
        hashes = {
            v: k
            for k, v in (
                line.split("  ", 1)
                for line in zipped.read("SHA256SUMS").decode().splitlines()
            )
        }
        assert set(hashes) == set(zipped.namelist()) - {"SHA256SUMS"}
        assert all(
            hashlib.sha256(zipped.read(k)).hexdigest() == v for k, v in hashes.items()
        )
        checks = packer.check_links(zipped)
        assert all(first[k] == v for k, v in checks.items())
    hashes["MIRAGE/README.md"] = "0" * 64
    with pytest.raises(ValueError, match="manifest"):
        packer._verify(output, hashes)


@pytest.mark.parametrize(
    "bad",
    [
        "[missing](../data/not-present.csv)",
        "[wrong case](../README.MD)",
        "[broken](main.md#measurements-2)",
        "[wrong line](../app.py#L1-L6)",
        "![asset](../art/missing.svg)",
        "[host](file:///tmp/not-in-archive)",
        "[escape](../../../other.csv)",
        '<a href="missing.md">Missing</a>',
    ],
)
def test_reject_link_and_preserve_previous_artifact(case, bad):
    source, _, output = case
    output.parent.mkdir()
    output.write_bytes(b"previously approved")
    with ZipFile(source, "a") as archive:
        archive.writestr("MIRAGE/docs/check.md", "Title\n" + bad)
    with pytest.raises(ValueError, match="MIRAGE/docs/check.md:2"):
        packer.package(*case)
    assert output.read_bytes() == b"previously approved"


@pytest.mark.parametrize(
    "bad",
    [
        "OTHER/missing-prefix.md",
        "MIRAGE/../escape",
        "MIRAGE/tmp\\bad",
        "MIRAGE/Readme.md",
        "MIRAGE/docs/main.md/nested",
        "MIRAGE/DOCS/other",
    ],
)
def test_path_collision_or_escape(case, bad):
    source, _, output = case
    with ZipFile(source, "a") as archive:
        archive.writestr(bad, b"x")
    with pytest.raises(ValueError):
        packer.package(*case)
    assert not output.exists()


def test_duplicate_and_symlink(case):
    source, receipts, output = case
    link = receipts / "link"
    link.symlink_to(source)
    with pytest.raises(ValueError, match="non-regular receipt"):
        packer.package(*case)
    link.unlink()
    with ZipFile(source, "a") as archive, pytest.warns(UserWarning, match="Duplicate"):
        archive.writestr("MIRAGE/README.md", "one more")
    with pytest.raises(ValueError, match="duplicate"):
        packer.package(*case)
    assert not output.exists()


def test_source_symlink_and_overlapping_paths(case):
    source, receipts, output = case
    with pytest.raises(ValueError, match="separate"):
        packer.package(source, receipts, receipts / "out.zip")
    with pytest.raises(ValueError, match="separate"):
        packer.package(source, receipts, source)
    with ZipFile(source, "a") as archive:
        info = ZipInfo("MIRAGE/pointer")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, b"../evidence/README.md")
    with pytest.raises(ValueError, match="non-regular source"):
        packer.package(*case)
    assert not output.exists()


def test_supplement_links_and_generated_targets(case):
    _, receipts, output = case
    guide = receipts / "README.md"
    guide.write_text("[checks](../SHA256SUMS) [metadata](../PACKAGE.json)")
    assert packer.package(*case)["relative_links"] == 13
    original = output.read_bytes()
    guide.write_text("[missing](study/absent.csv)")
    with pytest.raises(ValueError, match="evidence/README.md:1"):
        packer.package(*case)
    assert output.read_bytes() == original
