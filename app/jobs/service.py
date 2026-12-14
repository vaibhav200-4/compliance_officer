"""In-process analysis job lifecycle and upload persistence."""

from __future__ import annotations

import json
import threading
import time
import uuid
from traceback import format_tb
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO
from zipfile import BadZipFile, ZipFile

from app.compliance.gdpr_kb import GDPRKnowledgeBase
from app.core.config import get_settings
from app.core.artifacts import atomic_write_text
from app.core.logger import get_logger
from app.ingestion.loader import SUPPORTED_SUFFIXES, ExtractionError
from app.integrations.pinecone import PineconeManager
from app.jobs.orchestrator import ComplianceOrchestrator
from app.reports.generator import ComplianceReportGenerator

logger = get_logger()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobError(ValueError):
    """Input or lookup error safe to disclose to the caller."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


@lru_cache
def get_knowledge_base() -> GDPRKnowledgeBase:
    return GDPRKnowledgeBase()


class AnalysisJobs:
    def __init__(self, runtime_dir: Path | None = None, max_upload_bytes: int | None = None) -> None:
        self.runtime_dir = runtime_dir
        self.max_upload_bytes = max_upload_bytes
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._retry_lock = threading.Lock()
        runtime = self.runtime_dir or get_settings().runtime_dir
        self._state_dir = runtime / "job_states"
        for path in self._state_dir.glob("job_*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                if job["job_id"] != path.stem:
                    continue
                job["output_dir"] = runtime / "analysis_results" / path.stem
                job["file_path"] = runtime / "uploads" / Path(job["file_path"]).name if job["file_path"] else None
                if job["status"] in {"QUEUED", "RUNNING"}:
                    job.update(status="FAILED", failed_stage=job["stage"], stage="FINISHED",
                               failed_at=now(), finished_at=now(), report_ready=False,
                               error="The backend restarted before this assessment finished.",
                               message="Assessment interrupted. Retry to start a new run.")
                    self._record_transition(job)
                    self._persist(job)
                self._jobs[path.stem] = job
            except (OSError, ValueError, KeyError, TypeError):
                logger.exception("Could not restore saved assessment state.")

    def _persist(self, job: dict[str, Any]) -> None:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self._state_dir / f"{job['job_id']}.json", json.dumps(job, default=str))

    @staticmethod
    def _record_transition(job: dict[str, Any]) -> None:
        timeline = job.setdefault("transitions", [])
        if not timeline or (timeline[-1]["status"], timeline[-1]["stage"]) != (job["status"], job["stage"]):
            timeline.append({"status": job["status"], "stage": job["stage"], "at": now()})
            logger.info("job_id={} status={} stage={} failed_stage={}",
                        job["job_id"], job["status"], job["stage"], job.get("failed_stage"))

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            try:
                return self._jobs[job_id].copy()
            except KeyError:
                raise JobError(f"Analysis job '{job_id}' not found.", 404) from None

    def snapshots(self) -> list[dict[str, Any]]:
        with self._lock:
            return [job.copy() for job in self._jobs.values()]

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.update(fields)
            if fields.get("stage") == "FINISHED":
                job["finished_at"] = now()
                if job["status"] == "FAILED":
                    job["failed_at"] = job["finished_at"]
                elif job["status"] == "COMPLETED":
                    job["completed_at"] = job["finished_at"]
            self._record_transition(job)
            self._persist(job)

    def _claim(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs[job_id]
            if job["status"] != "QUEUED":
                return None
            job.update(
                status="RUNNING",
                started_at=now(),
                stage="INGESTING" if job["file_path"] else "SELECTING_DOCUMENT",
                message="Preparing the policy for analysis.",
            )
            self._record_transition(job)
            self._persist(job)
            return job.copy()

    def submit(
        self, *, filename: str | None, upload: BinaryIO | None,
        company_name: str, policy_name: str, start_article: int,
        end_article: int | None, document_id: str | None, content_type: str | None = None,
        retry_of: str | None = None,
    ) -> str:
        document_id = (document_id or "").strip() or None
        has_upload = upload is not None and bool(filename)
        if has_upload == bool(document_id):
            raise JobError("Provide exactly one of a policy upload or an existing document_id.")
        if has_upload and filename:
            suffix = Path(filename).suffix.lower()
            mime = (content_type or "").split(";", 1)[0].lower().strip()
            office = "application/vnd.openxmlformats-officedocument."
            specific = {
                ".pdf": {"application/pdf"},
                ".docx": {office + "wordprocessingml.document", "application/zip"},
                ".pptx": {office + "presentationml.presentation", "application/zip"},
                ".xlsx": {office + "spreadsheetml.sheet", "application/zip"},
                ".txt": {"text/plain"}, ".md": {"text/plain", "text/markdown"},
                ".csv": {"text/plain", "text/csv", "application/vnd.ms-excel"},
            }
            if suffix in specific and mime not in {"", "application/octet-stream", *specific[suffix]}:
                raise JobError("The upload media type does not match its file extension.", 415)

        kb = get_knowledge_base()
        try:
            start_article, end_article = kb.validate_article_range(start_article, end_article)
        except ValueError as exc:
            raise JobError(str(exc)) from exc

        settings = get_settings()
        runtime_dir = self.runtime_dir or settings.runtime_dir
        byte_limit = self.max_upload_bytes or settings.MAX_UPLOAD_BYTES
        job_id = f"job_{uuid.uuid4().hex}"
        output_dir = runtime_dir / "analysis_results" / job_id
        file_path = None
        try:
            if upload is not None and filename:
                file_path = self._save_upload(runtime_dir / "uploads", job_id, filename, upload, byte_limit)
            output_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            if file_path is not None:
                file_path.unlink(missing_ok=True)
            logger.exception("Could not allocate analysis job storage.")
            raise JobError("Unable to store the analysis job.", 500) from exc

        groups = [
            group
            for article in range(start_article, end_article + 1)
            for group in kb.get_groups(article)
        ]
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id, "status": "QUEUED", "stage": "QUEUED",
                "company_name": company_name, "policy_name": policy_name,
                "file_path": file_path, "output_dir": output_dir, "document_id": document_id,
                "start_article": start_article, "end_article": end_article,
                "current_article": start_article, "current_group": "",
                "total_articles": end_article - start_article + 1, "completed_articles": 0,
                "total_groups": len(groups), "completed_groups": 0, "processed_groups": 0,
                "total_obligations": sum(len(group.obligations) for group in groups),
                "completed_obligations": 0, "processed_obligations": 0, "failed_obligations": 0,
                "progress": 0, "progress_percent": 0.0, "elapsed_seconds": 0,
                "provider": settings.LLM_PROVIDER or "auto", "message": "Job queued.",
                "result": None, "report": None, "report_path": None, "report_ready": False,
                "error": None, "created_at": time.monotonic(),
                "submitted_at": now(),
                "document_name": Path(filename.replace("\\", "/")).name if filename else None,
                "document_bytes": file_path.stat().st_size if file_path else None,
                "input_document_id": document_id,
                "retry_of": retry_of,
            }
            try:
                self._record_transition(self._jobs[job_id])
                self._persist(self._jobs[job_id])
            except OSError as exc:
                self._jobs.pop(job_id)
                raise JobError("Unable to save assessment state.", 500) from exc
        return job_id

    def retry(self, job_id: str) -> str:
        with self._retry_lock:
            job = self.get(job_id)
            if job["status"] not in {"FAILED", "PARTIAL", "COMPLETED_WITH_FAILURES"}:
                raise JobError("Only failed or incomplete assessments can be retried.", 409)
            with self._lock:
                active_retry = next(
                    (item["job_id"] for item in self._jobs.values()
                     if item.get("retry_of") == job_id and item["status"] in {"QUEUED", "RUNNING"}),
                    None,
                )
            if active_retry:
                return active_retry
            fields = {key: job[key] for key in ("company_name", "policy_name", "start_article", "end_article")}
            if job.get("document_id"):
                return self.submit(
                    filename=None, upload=None, document_id=job["document_id"], retry_of=job_id, **fields,
                )
            if job["file_path"]:
                try:
                    with job["file_path"].open("rb") as upload:
                        return self.submit(
                            filename=job["document_name"], upload=upload, document_id=None,
                            retry_of=job_id, **fields,
                        )
                except FileNotFoundError as exc:
                    raise JobError("The original upload is unavailable. Upload the policy again.", 409) from exc
            return self.submit(
                filename=None, upload=None, document_id=job["input_document_id"], retry_of=job_id, **fields,
            )

    @staticmethod
    def _save_upload(directory: Path, job_id: str, filename: str, upload: BinaryIO, limit: int) -> Path:
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise JobError(f"Unsupported file type. Supported extensions: {', '.join(sorted(SUPPORTED_SUFFIXES))}.", 415)
        directory.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(c for c in Path(filename).stem if c.isalnum() or c in "_-")[:100]
        path = directory / f"{job_id}_{safe_name or 'policy'}{suffix}"
        size = 0
        contains_text = False
        utf16 = False
        office_parts = {".docx": "word/document.xml", ".pptx": "ppt/presentation.xml", ".xlsx": "xl/workbook.xml"}
        with path.open("xb") as target:
            try:
                while block := upload.read(64 * 1024):
                    size += len(block)
                    if size > limit:
                        raise JobError("Uploaded policy exceeds the size limit.", 413)
                    if suffix not in office_parts and suffix != ".pdf":
                        if size == len(block):
                            utf16 = block.startswith((b"\xff\xfe", b"\xfe\xff"))
                            if block.startswith((b"%PDF-", b"PK\x03\x04")):
                                raise JobError("The document contents do not match the text file extension.", 415)
                        if b"\x00" in block and not utf16:
                            raise JobError("Expected a text document.", 415)
                        contains_text |= bool(block.strip())
                    target.write(block)
                if not size:
                    raise JobError("Uploaded policy is empty.")
                if suffix not in office_parts and suffix != ".pdf" and not contains_text:
                    raise JobError("Uploaded policy is empty.")
                target.flush()
                if suffix == ".pdf":
                    with path.open("rb") as saved:
                        if not saved.read(5).startswith(b"%PDF-"):
                            raise JobError("Uploaded file is not a PDF.", 415)
                if suffix in office_parts:
                    try:
                        with ZipFile(path) as archive:
                            if office_parts[suffix] not in archive.namelist():
                                raise JobError(f"Uploaded file is not a valid {suffix} document.", 415)
                            if any(entry.flag_bits & 1 for entry in archive.infolist()):
                                raise JobError("Upload an unlocked copy of the document.", 422)
                            if sum(entry.file_size for entry in archive.infolist()) > limit * 10:
                                raise JobError("The expanded Office document exceeds the processing limit.", 413)
                    except BadZipFile as exc:
                        raise JobError(f"Uploaded file is not a valid {suffix} document.", 415) from exc
            except (JobError, OSError):
                target.close()
                path.unlink(missing_ok=True)
                raise
        return path

    def run(self, job_id: str) -> None:
        start_time = time.monotonic()
        try:
            job = self._claim(job_id)
        except OSError:
            logger.exception("Could not persist job claim for job_id={}", job_id)
            try:
                self._update(job_id, status="FAILED", stage="FINISHED", failed_stage="QUEUED",
                             error="Assessment storage is unavailable.", message="Unable to start analysis.")
            except OSError:
                logger.exception("Could not persist failure for job_id={}", job_id)
            return
        if job is None:
            return
        file_path = job["file_path"]
        company_name = job["company_name"]
        policy_name = job["policy_name"]
        start_article = job["start_article"]
        end_article = job["end_article"]
        document_id = job["document_id"]
        output_dir = job["output_dir"]
        stage = "INGESTING" if file_path is not None else "SELECTING_DOCUMENT"

        try:
            # 1. Optional policy ingestion
            if file_path is not None:
                logger.info("job_id={} stage={} document={} bytes={}", job_id, stage,
                            job.get("document_name"), job.get("document_bytes"))
                from app.ingestion.pipeline import IngestionPipeline

                pipeline = IngestionPipeline()
                def on_extracted() -> None:
                    nonlocal stage
                    stage = "PROCESSING"
                    self._update(job_id, stage=stage, message="Chunking and indexing the policy.")

                ingestion = pipeline.ingest(file_path, on_extracted=on_extracted)
                document_ids = ingestion.get("document_ids", [])
                if len(document_ids) != 1 or not document_ids[0]:
                    raise ValueError("Ingestion did not return a document ID for the uploaded policy.")
                document_id = document_ids[0]
                vector_store = pipeline.vector_store
            else:
                vector_store = PineconeManager()
                if document_id is None or not vector_store.has_document(document_id):
                    raise JobError("The selected document was not found in the policy index.")

            stage = "PROCESSING"
            self._update(job_id, document_id=document_id, stage=stage, message="Preparing assessment groups.")

            # 2. Compliance Analysis
            kb = get_knowledge_base()
            orchestrator = ComplianceOrchestrator(
                knowledge_base=kb,
                document_id=document_id,
                output_dir=output_dir,
                vector_store=vector_store,
                resume_dir=output_dir.parent / job["retry_of"] if job.get("retry_of") else None,
            )

            def on_progress(progress: dict[str, Any]) -> None:
                current = progress["processed_obligations"]
                total = progress["total_obligations"]
                percent = round(current * 100 / total, 1) if total else 0.0
                self._update(
                    job_id, **progress, progress_percent=percent, progress=percent,
                    message=f"Processed {current}/{total} obligations.",
                )

            logger.info(f"[{job_id}] ANALYSIS_START | articles {start_article}-{end_article}")
            stage = "ANALYZING"
            self._update(job_id, stage=stage, message="Analyzing policy evidence.")
            t_anal_start = time.perf_counter()
            result = orchestrator.run(
                start_article=start_article,
                end_article=end_article,
                resume=bool(job.get("retry_of")),
                company_name=company_name,
                policy_name=policy_name,
                obligation_progress_callback=on_progress,
            )
            t_anal_dur = time.perf_counter() - t_anal_start
            logger.info(f"[{job_id}] ANALYSIS_COMPLETE | duration={t_anal_dur:.2f}s")

            final_report = result.get("final_report")
            stage = "GENERATING_REPORT"
            self._update(
                job_id, stage=stage, message="Generating report.",
                result=result, report=final_report,
            )
            t_pdf_start = time.perf_counter()
            pdf_path = None
            analysis_status = result["status"]
            if analysis_status != "FAILED":
                try:
                    report_gen = ComplianceReportGenerator(output_dir=output_dir)
                    pdf_path = report_gen.generate_pdf_report(
                        analysis_data=result,
                        company_name=company_name,
                        policy_name=policy_name,
                        output_filename=f"{job_id}_report.pdf",
                    )
                    t_pdf_dur = time.perf_counter() - t_pdf_start
                    logger.info(f"[{job_id}] PDF_GENERATION_COMPLETE | duration={t_pdf_dur:.2f}s")
                except Exception as exc:
                    logger.error(f"[{job_id}] PDF_GENERATION_FAILED | error_type={type(exc).__name__}")

            elapsed = time.monotonic() - start_time
            report_ready = bool(pdf_path and pdf_path.is_file())
            final_status = analysis_status
            message = "Analysis and reports completed."
            if analysis_status == "FAILED":
                message = "No requested article was fully assessed. See the available analysis for technical failures."
            elif analysis_status == "COMPLETED_WITH_FAILURES":
                message = "Some requested articles could not be fully assessed. See the available analysis for details."
            elif analysis_status == "PARTIAL_REPORT" or not report_ready:
                final_status = "PARTIAL"
                message = "Analysis completed, but one or more reports could not be generated."
            logger.info(f"[{job_id}] TOTAL_JOB_TIME | total={elapsed:.2f}s")

            self._update(
                job_id,
                status=final_status,
                stage="FINISHED",
                **({"progress_percent": 100.0, "progress": 100} if not job["total_obligations"] else {}),
                completed_articles=result["completed"],
                total_articles=result["total"],
                failed_articles=result["failed_articles"],
                elapsed_seconds=round(elapsed, 1),
                result=result,
                report=final_report,
                report_path=str(pdf_path) if pdf_path else None,
                report_ready=report_ready,
                failed_stage="ANALYZING" if analysis_status in {"FAILED", "COMPLETED_WITH_FAILURES"}
                else "GENERATING_REPORT" if final_status == "PARTIAL" else None,
                error=message if final_status == "FAILED" else None,
                message=message,
            )
            logger.success(f"[{job_id}] Job finished in {elapsed:.1f}s with status={final_status}.")

        except Exception as exc:
            elapsed = time.monotonic() - start_time
            root = exc.__cause__ or exc
            logger.error("job_id={} stage={} category={} cause={} trace={}",
                         job_id, stage, type(exc).__name__, type(root).__name__,
                         "".join(format_tb(root.__traceback__)))
            if isinstance(exc, (JobError, ExtractionError)):
                error = str(exc)
            elif stage == "INGESTING":
                error = "Extraction failed"
            elif stage == "PROCESSING":
                error = "The policy could not be prepared or indexed. Check the configured services before retrying."
            else:
                error = "Analysis could not be completed due to a backend error."
            try:
                self._update(
                    job_id, status="FAILED", stage="FINISHED", failed_stage=stage,
                    error=error, elapsed_seconds=round(elapsed, 1),
                    message=f"Job failed: {error}", report_ready=False,
                )
            except OSError:
                logger.exception("Assessment failure could not be written to disk for job_id={}", job_id)
