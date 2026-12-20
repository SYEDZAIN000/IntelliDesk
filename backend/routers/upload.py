"""File upload and listing endpoints with validation and sanitization."""

import json
import re
import threading
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

import httpx
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend import config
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
from backend.rag.retriever import (
    EmbedderMismatchError,
    PDFPageLimitError,
    delete_document_chunks,
    ingest_pdf_with_stats,
)

router = APIRouter(prefix="/api", tags=["files"])

_TEXT_EXTENSIONS = {".csv", ".txt", ".py", ".js", ".java", ".cpp", ".c", ".go", ".rs"}
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DOC_ID_RE = re.compile(r"^[0-9a-f]{32}\.[a-z0-9]+$")
_OWNER_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_INDEX_LOCK = threading.Lock()
_INDEX_FILENAME = ".documents_index.json"


def get_owner_id(
    x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
) -> str:
    """Resolve and validate the caller's owner_id from X-Session-Id (default 'default')."""
    raw = (x_session_id or "").strip()
    if not raw:
        return "default"
    if not _OWNER_ID_RE.match(raw):
        raise HTTPException(status_code=400, detail="Invalid X-Session-Id header.")
    return raw


def _load_index(upload_dir: Path) -> dict[str, dict[str, Any]]:
    index_path = upload_dir / _INDEX_FILENAME
    if not index_path.exists():
        return {}
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_index(upload_dir: Path, data: dict[str, dict[str, Any]]) -> None:
    index_path = upload_dir / _INDEX_FILENAME
    tmp_index = upload_dir / f".tmp-{uuid4().hex}.json"
    tmp_index.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp_index.replace(index_path)


def _record_document(upload_dir: Path, entry: dict[str, Any]) -> None:
    with _INDEX_LOCK:
        index = _load_index(upload_dir)
        index[entry["doc_id"]] = entry
        _save_index(upload_dir, index)


def _remove_document_record(upload_dir: Path, doc_id: str, owner_id: str) -> dict[str, Any] | None:
    with _INDEX_LOCK:
        index = _load_index(upload_dir)
        entry = index.get(doc_id)
        if not entry or entry.get("owner_id") != owner_id:
            return None
        del index[doc_id]
        _save_index(upload_dir, index)
        return entry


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
async def upload(
    file: UploadFile = File(...),  # noqa: B008
    owner_id: str = Depends(get_owner_id),
) -> dict[str, str | int]:
    """Validate, stream to disk, ingest PDFs into ChromaDB, and record document metadata."""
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

    pages = 0
    chunks_ingested = 0
    if extension == ".pdf":
        try:
            pages, chunks_ingested = await run_in_threadpool(
                ingest_pdf_with_stats,
                destination,
                doc_id=stored_name,
                filename=safe_name,
                owner_id=owner_id,
                max_pages=config.MAX_PDF_PAGES,
            )
        except PDFPageLimitError as exc:
            destination.unlink(missing_ok=True)
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except EmbedderMismatchError as exc:
            destination.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except (httpx.HTTPError, RuntimeError) as exc:
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=503,
                detail=f"Embedding service unavailable while ingesting PDF: {exc}",
            ) from exc

        if chunks_ingested == 0:
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail=(
                    "PDF contains no extractable text "
                    "(scanned or image-only PDFs are not supported)."
                ),
            )

    doc_type = extension.lstrip(".")
    _record_document(
        upload_root,
        {
            "doc_id": stored_name,
            "filename": safe_name,
            "type": doc_type,
            "owner_id": owner_id,
            "size": total_bytes,
            "pages": pages,
            "chunks": chunks_ingested,
        },
    )

    return {
        "doc_id": stored_name,
        "filename": safe_name,
        "stored_name": stored_name,
        "type": doc_type,
        "size": total_bytes,
        "pages": pages,
        "chunks_ingested": chunks_ingested,
    }


@router.get("/files", dependencies=[Depends(require_api_key)])
async def files() -> list[dict[str, str | int]]:
    """List files stored by the upload endpoint."""
    return [
        {"filename": path.name, "size": path.stat().st_size}
        for path in sorted(UPLOAD_DIR.iterdir())
        if path.is_file() and not path.name.startswith(".tmp-") and path.name != _INDEX_FILENAME
    ]


@router.get("/documents", dependencies=[Depends(require_api_key)])
async def list_documents(owner_id: str = Depends(get_owner_id)) -> dict[str, list[dict[str, Any]]]:
    """List uploaded documents (PDF and non-PDF) scoped to the caller's owner_id."""
    upload_root = UPLOAD_DIR.resolve()
    with _INDEX_LOCK:
        index = _load_index(upload_root)
    docs = [
        {
            "doc_id": entry["doc_id"],
            "filename": entry["filename"],
            "type": entry.get("type", Path(entry["doc_id"]).suffix.lstrip(".")),
            "size": entry.get("size", 0),
            "pages": entry.get("pages", 0),
            "chunks": entry.get("chunks", 0),
        }
        for entry in index.values()
        if entry.get("owner_id") == owner_id
    ]
    return {"documents": docs}


@router.delete("/documents/{doc_id}", dependencies=[Depends(require_api_key)])
async def delete_document(
    doc_id: str,
    owner_id: str = Depends(get_owner_id),
) -> dict[str, Any]:
    """Validate doc_id, enforce owner_id, and delete Chroma chunks plus the stored file."""
    if not _DOC_ID_RE.match(doc_id) or Path(doc_id).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Invalid document ID format.")

    upload_root = UPLOAD_DIR.resolve()
    target = (upload_root / doc_id).resolve()
    if target.parent != upload_root:
        raise HTTPException(status_code=400, detail="Invalid document path.")

    entry = _remove_document_record(upload_root, doc_id, owner_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    chunks_removed = 0
    if Path(doc_id).suffix.lower() == ".pdf":
        chunks_removed = await run_in_threadpool(
            delete_document_chunks,
            doc_id,
            owner_id=owner_id,
        )

    if target.exists():
        target.unlink(missing_ok=True)

    return {
        "deleted": True,
        "doc_id": doc_id,
        "chunks_removed": chunks_removed,
    }
