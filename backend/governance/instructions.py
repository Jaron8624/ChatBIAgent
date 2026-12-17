"""Read deployment-owned planning notes. Never search the process working directory."""

import hashlib
import os
import stat
from pathlib import Path

LIMIT = 8192


def _entry(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("unsafe_instruction_path")
    return info


def _read(directory):
    for filename in ("AGENTS.override.md", "AGENTS.md"):
        path = directory / filename
        info = _entry(path)
        if info is None:
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("unsafe_instruction_file")
        if info.st_size > LIMIT:
            raise ValueError("instruction_budget_exceeded")
        with path.open("rb") as src:
            if not os.path.samestat(info, os.fstat(src.fileno())):
                raise ValueError("instruction_changed")
            data = src.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("instruction_budget_exceeded")
        text = data.decode("utf-8-sig").strip()
        if "\x00" in text:
            raise ValueError("invalid_instruction_text")
        if text:
            return text
    return ""


def load(tenant, domain, project):
    root = os.getenv("BUSINESS_INSTRUCTION_ROOT")
    if not root or tenant is None:
        return []
    parent = Path(root)
    if not parent.is_absolute() or parent.resolve() != parent or not tenant:
        raise ValueError("invalid_instruction_root")
    # Fixed depth and encoded components preserve case on Windows too.
    scopes = [
        ("tenant", hashlib.sha256(tenant.encode()).hexdigest()),
        ("domain", domain.encode().hex()),
    ]
    if project:
        scopes.append(("project", project.encode().hex()))
    notes = []
    remaining = LIMIT
    for scope, part in [("root", ""), *scopes]:
        parent = parent / part
        info = _entry(parent)
        if info is None and scope != "root":
            break
        if info is None or not stat.S_ISDIR(info.st_mode):
            raise ValueError("invalid_instruction_directory")
        text = _read(parent)
        remaining -= len(text.encode())
        if remaining < 0:
            raise ValueError("instruction_budget_exceeded")
        if text:
            notes.append({"scope": scope, "text": text})
    return notes
