from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from app.jobs.service import AnalysisJobs, JobError
from app.api.workspace import saved_job

router = APIRouter()
jobs = AnalysisJobs()


def _get_job(job_id: str) -> dict[str, Any]:
    try:
        job = jobs.get(job_id)
    except JobError as exc:
        job = saved_job(jobs, job_id) if exc.status_code == 404 else None
        if job is None:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    # Older saved reports predate the provisional marker.
    if job.get("report"):
        return {**job, "report": {**job["report"], "score_provisional": True}}
    return job


@router.post("/analyze", status_code=status.HTTP_202_ACCEPTED)
def start_analysis(
    background_tasks: BackgroundTasks,
    file: UploadFile | None = File(None),
    company_name: str = Form("Target Organization"),
    policy_name: str = Form("Privacy Policy Document"),
    start_article: int = Form(1),
    end_article: int | None = Form(None),
    document_id: str | None = Form(None),
) -> Dict[str, Any]:
    """
    Start background analysis for one uploaded or previously indexed policy.
    Pass an existing document_id from a prior job's status to reuse its policy.
    """
    try:
        job_id = jobs.submit(
            filename=file.filename if file else None, upload=file.file if file else None,
            company_name=company_name, policy_name=policy_name, start_article=start_article,
            end_article=end_article, document_id=document_id,
            content_type=file.content_type if file else None,
        )
    except JobError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    background_tasks.add_task(jobs.run, job_id)

    return {
        "job_id": job_id,
        "status": "QUEUED",
        "message": "Analysis started in background.",
    }


@router.get("/analyze/{job_id}/status")
async def get_analysis_status(job_id: str) -> Dict[str, Any]:
    """Get current status and progress of an analysis job."""
    job = _get_job(job_id)
    now = time.monotonic()
    raw_status = str(job.get("status", "QUEUED")).upper()
    elapsed = round(now - job["created_at"], 1) if raw_status == "RUNNING" else job.get("elapsed_seconds", 0)

    return {
        "job_id": job["job_id"],
        "document_id": job.get("document_id"),
        "status": raw_status,
        "stage": job.get("stage", "ANALYZING"),
        "current_article": job.get("current_article", 1),
        "total_articles": job.get("total_articles", 99),
        "current_group": job.get("current_group", ""),
        "completed_groups": job.get("completed_groups", 0),
        "total_groups": job.get("total_groups", 0),
        "processed_groups": job.get("processed_groups", 0),
        "total_obligations": job.get("total_obligations", 0),
        "completed_obligations": job.get("completed_obligations", 0),
        "processed_obligations": job.get("processed_obligations", 0),
        "failed_obligations": job.get("failed_obligations", 0),
        "completed_articles": job.get("completed_articles", 0),
        "failed_articles": job.get("failed_articles", []),
        "progress_percent": job.get("progress_percent", 0.0),
        "progress": job.get("progress", 0),
        "elapsed_seconds": elapsed,
        "provider": job.get("provider", "gemini"),
        "message": job.get("message", ""),
        "company_name": job.get("company_name"),
        "document_name": job.get("document_name") or job.get("policy_name"),
        "failed_stage": job.get("failed_stage"),
        **{key: job.get(key) for key in ("submitted_at", "started_at", "finished_at", "completed_at", "failed_at")},
        "error": job.get("error"),
        "report_ready": job.get("report_ready", False),
        "result_ready": job.get("result") is not None,
        "report": job.get("report"),
        "report_path": f"/api/analyze/{job_id}/download" if job.get("report_ready") else None,
    }


@router.post("/analyze/{job_id}/retry", status_code=202)
def retry_analysis(job_id: str, background_tasks: BackgroundTasks) -> dict:
    try:
        retry_id = jobs.retry(job_id)
    except JobError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    background_tasks.add_task(jobs.run, retry_id)
    return {"job_id": retry_id, "status": "QUEUED"}


@router.get("/analyze/{job_id}/result")
async def get_analysis_result(job_id: str) -> Dict[str, Any]:
    """Get structured JSON result of a completed analysis job."""
    job = _get_job(job_id)

    if job.get("result") is not None:
        if job.get("report"):
            return job["report"]
        return {key: value for key, value in job["result"].items()
                if key not in {"output_dir", "report_path", "report_md_path"}}

    if job["status"] == "FAILED":
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Job failed: {job.get('error')}",
        )

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Job is currently {job['status']}; results not ready.",
    )


@router.get("/analyze/{job_id}/report")
@router.get("/analyze/{job_id}/download")
async def download_analysis_report(job_id: str) -> FileResponse:
    """Download the generated PDF compliance report."""
    job = _get_job(job_id)
    if not job.get("report_ready") or not job.get("report_path"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job status is '{job.get('status')}'; PDF report is not ready.",
        )

    report_path = Path(job["report_path"])
    try:
        file_size = report_path.stat().st_size
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Generated PDF report file not found on server.",
        ) from None

    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="PDF report file is empty or corrupted.",
        )

    company_safe = "".join(c for c in job.get("company_name", "Organization") if c.isalnum() or c in (" ", "_")).strip().replace(" ", "_")
    download_filename = f"{company_safe}_GDPR_Report.pdf"

    return FileResponse(
        path=str(report_path),
        media_type="application/pdf",
        filename=download_filename,
    )
