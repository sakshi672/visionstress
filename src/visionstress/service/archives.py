"""Strict ZIP ingestion for flat YOLO datasets."""

import re
import stat
import zipfile
from pathlib import Path, PurePosixPath

from .yolo_data import validate_yolo_dataset

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_EXPANDED_BYTES = 512 * 1024 * 1024
MAX_ENTRIES = 1003
MAX_RATIO = 200
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")


def _safe_member(info: zipfile.ZipInfo) -> Path | None:
    name = info.filename
    if "\\" in name or ":" in name or "\x00" in name or name.startswith("/"):
        raise ValueError("Unsafe archive path")
    path = PurePosixPath(name)
    if any(part in (".", "..") for part in path.parts):
        raise ValueError("Unsafe archive path")
    if info.is_dir():
        if name not in ("images/", "labels/"):
            raise ValueError("Archive contains an unexpected directory")
        return None
    if name == "classes.json":
        pass
    elif len(path.parts) == 2 and path.parts[0] in ("images", "labels") and SAFE_NAME.fullmatch(path.parts[1]):
        pass
    else:
        raise ValueError("Archive must contain only flat images/, labels/, and classes.json")
    mode = info.external_attr >> 16
    file_type = stat.S_IFMT(mode)
    if file_type not in (0, stat.S_IFREG) or info.flag_bits & 1:
        raise ValueError("Archive contains a link, special file, or encrypted entry")
    return Path(*path.parts)


def extract_yolo_zip(archive_path: Path, destination: Path, allowed_root: Path) -> dict:
    """Inspect the central directory and stream only permitted entries to a new directory."""
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            if not members or len(members) > MAX_ENTRIES:
                raise ValueError("Archive has an invalid entry count")
            checked: list[tuple[zipfile.ZipInfo, Path]] = []
            seen: set[str] = set()
            total = 0
            for info in members:
                relative = _safe_member(info)
                if relative is None:
                    continue
                key = str(relative).casefold()
                if key in seen:
                    raise ValueError("Archive contains duplicate paths")
                seen.add(key)
                if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise ValueError("Unsupported archive compression")
                if str(relative) == "classes.json":
                    per_file_limit = 100_000
                elif relative.parts[0] == "labels":
                    per_file_limit = 1024 * 1024
                else:
                    per_file_limit = 20 * 1024 * 1024
                if info.file_size > per_file_limit:
                    raise ValueError("Archive entry exceeds file size limit")
                total += info.file_size
                if total > MAX_EXPANDED_BYTES or info.file_size > max(1024, info.compress_size * MAX_RATIO):
                    raise ValueError("Archive exceeds decompression limits")
                checked.append((info, relative))
            if "classes.json" not in seen:
                raise ValueError("Archive requires classes.json")
            destination.mkdir()
            for folder in ("images", "labels"):
                (destination / folder).mkdir()
            for info, relative in checked:
                target = destination / relative
                if not target.resolve().is_relative_to(destination.resolve()):
                    raise ValueError("Unsafe archive path")
                written = 0
                with archive.open(info) as source, target.open("xb") as output:
                    while chunk := source.read(1024 * 1024):
                        written += len(chunk)
                        if written > info.file_size or written > MAX_EXPANDED_BYTES:
                            raise ValueError("Archive entry exceeds declared size")
                        output.write(chunk)
                if written != info.file_size:
                    raise ValueError("Archive entry size mismatch")
    except (zipfile.BadZipFile, RuntimeError, EOFError) as error:
        raise ValueError("Invalid ZIP archive") from error
    return validate_yolo_dataset(destination, allowed_root)
