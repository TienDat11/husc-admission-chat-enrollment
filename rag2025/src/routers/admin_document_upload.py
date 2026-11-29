"""Document upload endpoint — ticket T04.

Admins upload a PDF/DOCX/XLSX and get a read report plus draft records.
The magic-byte check, the size cap, and the parse isolation all live
down the line (:mod:`src.services.source_document_service` →
:mod:`src.services.document_parser`); this module is the HTTP seam:
multipart in, the report out, and the typed 4xx/415/409 mapping.
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field, computed_field
from sqlalchemy import text

from src.app.executors import IO_EXECUTOR
from src.domain.admin_identity import AdminAction, Identity
from src.routers.admin_auth import current_identity, require_action
from src.routers.admin_rate_limit import upload_rate_limit
from src.services.source_document_service import (
    DocumentAlreadyRegistered,
    SourceDocumentError,
    UploadPageLimit,
    UploadParseFailed,
    UploadRejected,
    UploadResult,
)

# The same service accessor the registry routes use: the app's configured
# service wins, otherwise the store + ledger on ``app.state`` are enough.
# Reused rather than reimplemented — an upload that reaches the registry
# must obey the same ledger-mandatory rule as a register.
from src.routers.admin_source_documents import _writable_service  # noqa: E402

router = APIRouter(prefix="/source-documents", tags=["admin-document-upload"])

#: Route budget: 20 MB per upload. Above it the request is 400 — the
#: operator splits the document or re-scans smaller, never silently drops.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
#: Upload is copied to disk in chunks of this size; never the whole body in RAM.
CHUNK_SIZE = 1024 * 1024
#: Only this many uploads may parse at once; others get 429 immediately.
PARSE_MAX_CONCURRENT_DEFAULT = 1
BUSY_MESSAGE = "Hệ thống đang xử lý một tài liệu khác, vui lòng thử lại sau ít phút"
BUSY_RETRY_AFTER_S = 30
_active_parses = 0


def _parse_limit() -> int:
    try:
        return max(1, int(os.getenv("PARSE_MAX_CONCURRENT", PARSE_MAX_CONCURRENT_DEFAULT)))
    except ValueError:
        return PARSE_MAX_CONCURRENT_DEFAULT


async def _spool_upload(file: UploadFile) -> Path:
    """Copy the upload to a temp file chunk by chunk; 413 once over the cap."""
    loop = asyncio.get_running_loop()
    fd, name = tempfile.mkstemp(prefix="upload-", suffix=".part")
    path = Path(name)
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"file exceeds {MAX_UPLOAD_BYTES} bytes; the limit is {MAX_UPLOAD_BYTES}",
                    )
                await loop.run_in_executor(IO_EXECUTOR, out.write, chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _parse_from_path(service, path: Path, filename: str, **kwargs):
    """Runs on IO_EXECUTOR: read the spooled file and register it."""
    return service.upload_document(path.read_bytes(), filename, **kwargs)


#: Pages the parser will read before it stops and asks for a smaller file.
MAX_PAGES = 300

_UPLOAD_ERRORS: dict[type[SourceDocumentError], int] = {
    UploadRejected: 415,
    DocumentAlreadyRegistered: 409,
    UploadPageLimit: 400,
    UploadParseFailed: 400,
}


class UploadReport(BaseModel):
    """What the upload read, and what it produced.

    ``report`` is the read report the ticket asks for (page count,
    characters per page, scan pages, PII flag, table count); ``warnings``
    is the Vietnamese operator-facing explanation of anything odd — a
    scan-only document, a PII flag, a read failure. ``draft_record_ids``
    is empty exactly when no draft was created: an image-only or
    unreadable document reports rather than drafts an empty record. A
    PDF/DOCX drafts at most one record; an XLSX drafts one per data row
    (ticket T17).
    """

    document_id: str
    sha256: str
    kind: str
    report: UploadParseReport
    draft_record_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    parse_job_id: str

    @computed_field  # type: ignore[prop-decorator]
    @property
    def draft_record_id(self) -> str | None:
        """The primary draft id — the first row's for a spreadsheet, else None."""
        return self.draft_record_ids[0] if self.draft_record_ids else None


class UploadParseReport(BaseModel):
    """The read report itself: what the parser saw, page by page."""

    page_count: int
    chars_per_page: float
    scan_pages: list[int]
    pii_detected: bool
    table_count: int


def _parse_job_id(sha256: str) -> str:
    """Deterministic UUID of the parse job for these bytes; a retry names the same job."""
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"parse:{sha256}"))


_UPSERT_PARSE_JOB_SQL = text(
    """
INSERT INTO ingestion_jobs (job_id, kind, payload, state, priority, attempt, max_attempts,
                            progress, idempotency_key, created_by)
VALUES (CAST(:job_id AS uuid), 'parse', CAST(:payload AS jsonb), 'ready_for_review', 100, 1, 3,
        CAST(:progress AS jsonb), :idempotency_key, :actor_id)
ON CONFLICT (job_id) DO UPDATE SET state = EXCLUDED.state, progress = EXCLUDED.progress,
                                   updated_at = now()
"""
)


async def _record_parse_job(engine, result: UploadResult, *, actor_id: str) -> None:
    """Persist the parse job so ``GET /admin/jobs/{parse_job_id}`` answers after upload."""
    payload = {"document_id": result.document_id, "sha256": result.sha256, "kind": result.kind}
    progress = {"done": result.page_count, "total": result.page_count, "stage": "parsed"}
    async with engine.begin() as conn:
        await conn.execute(
            _UPSERT_PARSE_JOB_SQL,
            {
                "job_id": _parse_job_id(result.sha256),
                "payload": json.dumps(payload),
                "progress": json.dumps(progress),
                "idempotency_key": result.sha256,
                "actor_id": actor_id,
            },
        )


def _view(result: UploadResult) -> UploadReport:
    return UploadReport(
        document_id=result.document_id,
        sha256=result.sha256,
        parse_job_id=_parse_job_id(result.sha256),
        kind=result.kind,
        report=UploadParseReport(
            page_count=result.page_count,
            chars_per_page=result.chars_per_page,
            scan_pages=list(result.scan_pages),
            pii_detected=result.pii_detected,
            table_count=result.table_count,
        ),
        draft_record_ids=list(result.draft_record_ids),
        warnings=list(result.warnings),
    )


@router.post(
    "/upload",
    response_model=UploadReport,
    status_code=202,
    dependencies=[
        Depends(require_action(AdminAction.RECORDS_CREATE)),
        Depends(upload_rate_limit),
    ],
)
async def upload_source_document(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    identity: Identity = Depends(current_identity),
) -> UploadReport:
    """Upload a PDF/DOCX/XLSX, read it in a subprocess, and draft records.

    - magic bytes decide the kind; the extension is not read at all, so
      a ``.exe`` renamed ``.pdf`` is 415;
    - the same bytes again are 409 (the registry's content-hash key);
    - 20 MB cap and 300-page cap are 400;
    - a decompression bomb is refused *in the parser subprocess* and the
      route answers 400 while ``/v2/query`` keeps serving — the
      isolation is the whole point of the ticket;
    - an XLSX drafts one record per data row (ticket T17).
    """
    global _active_parses
    if _active_parses >= _parse_limit():
        raise HTTPException(
            status_code=429,
            detail=BUSY_MESSAGE,
            headers={"Retry-After": str(BUSY_RETRY_AFTER_S)},
        )
    _active_parses += 1
    try:
        service = _writable_service(request)
        filename = file.filename or "upload"
        path = await _spool_upload(file)
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                IO_EXECUTOR,
                lambda: _parse_from_path(
                    service,
                    path,
                    filename,
                    actor_id=identity.actor_id,
                    role=identity.role.value,
                    max_pages=MAX_PAGES,
                ),
            )
        except SourceDocumentError as exc:
            status = _UPLOAD_ERRORS.get(type(exc), 400)
            if isinstance(exc, UploadParseFailed) and exc.code == "PARSE_MEMORY_LIMIT":
                # The only coded refusal: a server resource limit (503), not a bad file.
                raise HTTPException(
                    status_code=503,
                    detail={"code": exc.code, "message": str(exc)},
                ) from exc
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        finally:
            path.unlink(missing_ok=True)
    finally:
        _active_parses -= 1
    engine = getattr(request.app.state, "db_engine", None)
    if engine is not None:
        await _record_parse_job(engine, result, actor_id=identity.actor_id)
    return _view(result)
