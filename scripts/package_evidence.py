"""Assemble a reviewed MIRAGE source ZIP and a sanitized receipt tree for offline use."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import stat
import tempfile
import unicodedata
from typing import IO
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

MARKDOWN = (".md", ".markdown")
HTML = (".htm", ".html", ".svg")
# Inline links, images, link definitions and embedded HTML links in the project guides.
TARGET = re.compile(
    r"""(?:\]\(\s*|^\s{0,3}\[[^\]\n]+\]:[ \t]*)(?:<([^>\n]+)>|((?:\\.|\([^()\n]*\)|[^()\s])+))"""
    r"""|<[^>\n]+?\b(?:src|href)\s*=\s*["']([^"']+)["']""",
    re.M | re.I,
)


def _prose(text: str) -> str:
    """Ignore fenced examples while preserving line numbers."""
    lines = []
    fence = ""
    for line in text.splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if fence:
            if (
                marker
                and marker[1].startswith(fence)
                and not line[marker.end() :].strip()
            ):
                fence = ""
            lines.append("")
        elif marker:
            fence = marker[1]
            lines.append("")
        else:
            lines.append(line)
    return "\n".join(lines)


def _anchors(text: str, markdown: bool) -> set[str]:
    anchors = set(
        re.findall(r"""<[^>]*?\b(?:id|name)\s*=\s*["']([^"']+)["']""", text, re.I)
    )
    if markdown:
        headings = re.compile(
            r"^ {0,3}#{1,6}[ \t]+(.+?)\s*#*\s*$|^([^\n]+)\n {0,3}(?:=+|-+)[ \t]*$", re.M
        )
        for match in headings.finditer(text):
            heading = match[1] or match[2]
            heading = re.sub(r"!?\[([^\]]+)\]\([^)]*\)", r"\1", heading)
            heading = html.unescape(re.sub(r"<[^>]*>", "", heading))
            base = re.sub(r"[^\w -]", "", heading.strip().lower()).replace(" ", "-")
            slug = base
            count = 0
            while slug in anchors:
                count += 1
                slug = f"{base}-{count}"
            anchors.add(slug)
    return anchors


def check_links(archive: ZipFile, *, preparing: bool = False) -> dict[str, int]:
    """Resolve links using only the archive index, even on a case-insensitive host."""
    files = {p.filename for p in archive.infolist() if not p.is_dir()}
    if preparing:
        # A receipt index may point back to the two generated root files.
        files.update(("PACKAGE.json", "SHA256SUMS"))
    directories = {
        str(parent) for name in files for parent in PurePosixPath(name).parents
    }
    docs = {
        n: _prose(archive.read(n).decode("utf-8-sig"))
        for n in files
        if n.lower().endswith(MARKDOWN)
    }
    anchors = {n: _anchors(text, True) for n, text in docs.items()}
    errors = []
    links = fragments = 0
    for name, text in sorted(docs.items()):
        text = re.sub(r"(`+)[^\n]*?\1", "", text)
        for found in TARGET.finditer(text):
            dest = html.unescape(next(item for item in found.groups() if item))
            dest = re.sub(r"\\([()])", r"\1", dest)
            url = urlsplit(dest)
            if (url.netloc and not url.scheme) or url.scheme in {
                "http",
                "https",
                "mailto",
                "tel",
                "doi",
                "data",
            }:
                continue
            links += 1
            value = unquote(url.path)
            fragment = unquote(url.fragment)
            path = (
                posixpath.normpath(posixpath.join(posixpath.dirname(name), value))
                if value
                else name
            )
            issue = f"{name}:{text.count(chr(10), 0, found.start()) + 1} -> {dest}"
            if (
                url.scheme
                or path.startswith("/")
                or (path not in files and path not in directories)
            ):
                errors.append(issue)
                continue
            if not fragment:
                continue
            fragments += 1
            if path in directories:
                path = posixpath.join(path, "README.md")
            if path.lower().endswith(HTML) and path not in anchors:
                anchors[path] = _anchors(archive.read(path).decode("utf-8-sig"), False)
            if path in anchors:
                if fragment not in anchors[path]:
                    errors.append(issue)
            elif path.lower().endswith(MARKDOWN):
                errors.append(issue)
            elif fragment.startswith("L"):
                line = re.fullmatch(r"L(\d+)(?:-L?(\d+))?", fragment)
                if not line or not 1 <= int(line[1]) <= int(line[2] or line[1]) <= len(
                    archive.read(path).splitlines()
                ):
                    errors.append(issue)
            elif not (
                path.lower().endswith(".pdf")
                and re.fullmatch(r"page=[1-9]\d*", fragment)
            ):
                errors.append(issue)
    if errors:
        raise ValueError("broken offline links\n" + "\n".join(errors))
    return dict(markdown_files=len(docs), relative_links=links, fragments=fragments)


def _inventory(source: ZipFile, receipts: Path):
    """Reject traversal, ambiguous names, symlinks and file-directory collisions."""
    members: dict[str, ZipInfo | Path] = {}
    names: dict[str, tuple[str, bool]] = {}
    explicit = set()

    def add(name: str, entry: ZipInfo | Path, directory: bool):
        parts = name.split("/")
        if any(
            part in {"", ".", ".."} or part.endswith((".", " ")) for part in parts
        ) or re.search(r"[\\:\x00-\x1f\x7f]", name):
            raise ValueError(f"unsafe archive path {name!r}")
        if name in explicit:
            raise ValueError(f"duplicate archive path {name}")
        explicit.add(name)
        for n in range(1, len(parts) + 1):
            path = "/".join(parts[:n])
            canonical = unicodedata.normalize("NFC", path).casefold()
            signature = path, directory or n < len(parts)
            if names.setdefault(canonical, signature) != signature:
                raise ValueError(f"archive path collision {path}")
        if not directory:
            members[name] = entry

    for info in source.infolist():
        name = info.filename
        if not name.startswith("MIRAGE/") or name != info.orig_filename:
            raise ValueError(f"expected MIRAGE/ source prefix, got {name!r}")
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG):
            raise ValueError(f"non-regular source member {name}")
        add(name.removesuffix("/"), info, info.is_dir())
    if "MIRAGE/README.md" not in members:
        raise ValueError("missing MIRAGE/README.md")
    # Walk explicitly. Recursive globbing can silently skip unreadable subtrees.
    pending = [receipts]
    while pending:
        for path in pending.pop().iterdir():
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError(f"non-regular receipt {path.name}")
            add(
                "evidence/" + path.relative_to(receipts).as_posix(), path, path.is_dir()
            )
            if path.is_dir():
                pending.append(path)
    return members


def _entry(name: str, executable: bool = False) -> ZipInfo:
    info = ZipInfo(name)
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | (0o755 if executable else 0o644)) << 16
    info.compress_type = ZIP_DEFLATED
    return info


def _stream(reader: IO[bytes], output: IO[bytes] | None = None) -> str:
    digest = hashlib.sha256()
    while chunk := reader.read(1024 * 1024):
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
    return digest.hexdigest()


def _verify(path: Path, hashes: dict[str, str]) -> dict[str, int]:
    with ZipFile(path) as archive:
        expected = set(hashes) | {"SHA256SUMS"}
        if set(archive.namelist()) != expected or len(archive.infolist()) != len(
            expected
        ):
            raise ValueError("archive inventory changed")
        if archive.read("SHA256SUMS") != _manifest(hashes):
            raise ValueError("archive checksum manifest changed")
        for name, expected_digest in hashes.items():
            with archive.open(name) as data:
                if _stream(data) != expected_digest:
                    raise ValueError(f"archive digest mismatch {name}")
        return check_links(archive)


def _manifest(hashes):
    return "".join(
        f"{digest}  {name}\n" for name, digest in sorted(hashes.items())
    ).encode()


def package(source: Path, receipts: Path, destination: Path) -> dict:
    if not receipts.is_dir() or receipts.is_symlink():
        raise ValueError("expected a regular receipt directory")
    if (
        destination.resolve() == source.resolve()
        or destination.is_symlink()
        or destination.resolve().is_relative_to(receipts.resolve())
        or source.resolve().is_relative_to(receipts.resolve())
    ):
        raise ValueError("source, receipts and output paths must be separate")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        path = Path(directory) / "package.zip"
        hashes: dict[str, str] = {}
        with source.open("rb") as fp:
            source_sha = hashlib.file_digest(fp, "sha256").hexdigest()
            fp.seek(0)
            with ZipFile(fp) as archive, ZipFile(path, "x") as out:
                files = _inventory(archive, receipts)
                commit = (
                    archive.comment.decode("ascii")
                    if re.fullmatch(rb"[0-9a-f]{40}(?:[0-9a-f]{24})?", archive.comment)
                    else None
                )
                if commit:
                    out.comment = archive.comment
                for name, item in sorted(files.items()):
                    executable = isinstance(item, ZipInfo) and bool(
                        item.external_attr >> 16 & 0o111
                    )
                    reader = (
                        archive.open(item)
                        if isinstance(item, ZipInfo)
                        else item.open("rb")
                    )
                    with (
                        reader as src,
                        out.open(
                            _entry(name, executable), "w", force_zip64=True
                        ) as output,
                    ):
                        hashes[name] = _stream(src, output)
        with ZipFile(path) as packaged:
            checks = check_links(packaged, preparing=True)
        count = sum(n.startswith("MIRAGE/") for n in files)
        metadata = dict(
            source_zip_sha256=source_sha,
            git_commit=commit,
            source_files=count,
            evidence_files=len(files) - count,
            **checks,
        )
        data = (json.dumps(metadata, sort_keys=True, indent=2) + "\n").encode()
        with ZipFile(path, "a") as out:
            out.writestr(_entry("PACKAGE.json"), data)
            hashes["PACKAGE.json"] = hashlib.sha256(data).hexdigest()
            out.writestr(_entry("SHA256SUMS"), _manifest(hashes))
        if _verify(path, hashes) != checks:
            raise ValueError("offline documentation changed")
        os.replace(path, destination)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            package(args.source, args.receipts, args.destination), sort_keys=True
        )
    )
