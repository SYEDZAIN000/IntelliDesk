"""File upload and listing endpoints with validation and sanitization."""

import re
from pathlib import Path, PurePosixPath
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from backend.auth import require_api_key
from backend.config import (
    ALLOWED_EXTENSIONS,
    MAX_CSV_SIZE_MB,
    MAX_PDF_SIZE_MB,
    MAX_TEXT_SIZE_MB,
    MAX_UPLOAD_DIR_MB,
    UPLOAD_CHUNK_SIZE,
    UPLOAD_DIR,
)

router = APIRouter(prefix="/api", tags=["files"])

_TEXT_EXTENSIONS = {".csv", ".txt", ".py", ".js", ".java", ".cpp", ".c", ".go", ".rs"}
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(raw_name: str | None) -> str:
    """Strip directory traversal, control chars, and unsafe characters from a filename."""
    cleaned = "".join(ch for ch in (raw_name or "") if ord(ch) >= 32 and ord(ch) != 127)
    cleaned = cleaned.replace("\\", "/")
    basename = PurePosixPath(cleaned).name
    if not basename or basename in {".", ".."}:
        return ""

    suffix = Path(basename).suffix.lower()
    stem = Path(basename).stem
    safe_stem = _SAFE_STEM_RE.sub("_", stem).strip("._-")
    if not safe_stem:
        safe_stem = "upload"
    return f"{safe_stem[:120]}{suffix}"


def _max_bytes(extension: str) -> int:
    if extension == ".pdf":
        limit_mb = MAX_PDF_SIZE_MB
    elif extension in {".csv", ".xlsx", ".xls"}:
        limit_mb = MAX_CSV_SIZE_MB
    else:
        limit_mb = MAX_TEXT_SIZE_MB
    return limit_mb * 1024 * 1024


def _current_upload_dir_bytes(upload_dir: Path) -> int:
    return sum(path.stat().st_size for path in upload_dir.iterdir() if path.is_file())


def _validate_content(extension: str, head: bytes, file_path: Path) -> None:
    if not head:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if extension == ".pdf" and not head.startswith(b"%PDF-"):
        raise HTTPException(status_code=415, detail="Invalid PDF file header.")

    if extension == ".xlsx" and not head.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        raise HTTPException(status_code=415, detail="Invalid XLSX archive header.")

    if extension == ".xls" and not head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        raise HTTPException(status_code=415, detail="Invalid XLS file header.")

    if extension in _TEXT_EXTENSIONS:
        raw = file_path.read_bytes()
        if b"\x00" in raw:
            raise HTTPException(status_code=415, detail="Binary null bytes are not allowed.")
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=415, detail="Text files must be valid UTF-8.") from exc


@router.post("/upload", dependencies=[Depends(require_api_key)])
async def upload(file: UploadFile = File(...)) -> dict[str, str | int]:  # noqa: B008
    """Validate, stream to disk, and store an allowed upload with a generated name."""
    safe_name = sanitize_filename(file.filename)
    extension = Path(safe_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {extension or 'none'}",
        )

    limit_bytes = _max_bytes(extension)
    dir_limit_bytes = MAX_UPLOAD_DIR_MB * 1024 * 1024
    existing_bytes = _current_upload_dir_bytes(UPLOAD_DIR)

    stored_name = f"{uuid4().hex}{extension}"
    upload_root = UPLOAD_DIR.resolve()
    temp_path = upload_root / f".tmp-{stored_name}"
    destination = upload_root / stored_name
    if destination.parent != upload_root:
        raise HTTPException(status_code=400, detail="Invalid upload destination.")

    total_bytes = 0
    head = b""
    try:
        with temp_path.open("wb") as handle:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                if len(head) < 16:
                    head += chunk[: 16 - len(head)]
                total_bytes += len(chunk)
                if total_bytes > limit_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the configured size limit.",
                    )
                if existing_bytes + total_bytes > dir_limit_bytes:
                    raise HTTPException(
                        status_code=507,
                        detail="Upload storage quota exceeded.",
                    )
                handle.write(chunk)

        _validate_content(extension, head, temp_path)
        temp_path.replace(destination)
    except Exception:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise

    return {
        "filename": safe_name,
        "stored_name": stored_name,
        "size": total_bytes,
    }


@router.get("/files", dependencies=[Depends(require_api_key)])
async def files() -> list[dict[str, str | int]]:
    """List files stored by the upload endpoint."""
    return [
        {"filename": path.name, "size": path.stat().st_size}
        for path in sorted(UPLOAD_DIR.iterdir())
        if path.is_file() and not path.name.startswith(".tmp-")
    ]
