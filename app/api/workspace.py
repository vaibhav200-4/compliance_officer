"""Read-only data for the workspace UI. These routes never call AI providers."""

import json
import re
from datetime import datetime, timezone

from fastapi import APIRouter

from app.core.config import get_settings
from app.jobs.service import AnalysisJobs, get_knowledge_base

router = APIRouter(tags=["Workspace"])
JOB_NAME = re.compile(r"job_[a-f0-9]{8,32}")


def saved_job(jobs: AnalysisJobs, job_id: str) -> dict | None:
    if JOB_NAME.fullmatch(job_id) is None:
        return None
    root = (jobs.runtime_dir or get_settings().runtime_dir) / "analysis_results"
    directory = root / job_id
    report_path = directory / "final_report.json"
    pdf = directory / f"{job_id}_report.pdf"
    try:
        if directory.is_symlink() or report_path.is_symlink() or pdf.is_symlink():
            return None
        report = json.loads(report_path.read_text(encoding="utf-8"))
        has_pdf = pdf.is_file() and pdf.stat().st_size > 0
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict) or not isinstance(report.get("article_results"), dict):
        return None
    status = report.get("status", "PARTIAL")
    if status == "COMPLETED" and not has_pdf:
        status = "PARTIAL"
    return {
        "job_id": job_id, "status": status, "stage": "FINISHED",
        "company_name": report.get("company_name"), "policy_name": report.get("policy_name"),
        "report": report, "result": report, "report_ready": has_pdf,
        "report_path": str(pdf) if has_pdf else None,
        "message": "Assessment restored from its saved report.",
    }


@router.get("/assessments")
def assessments() -> dict:
    from app.api.routes.policy import jobs

    root = (jobs.runtime_dir or get_settings().runtime_dir) / "analysis_results"
    records = {job["job_id"]: job for job in jobs.snapshots()}
    for path in root.glob("job_*"):
        if path.name not in records and (job := saved_job(jobs, path.name)) is not None:
            records[path.name] = job
    summaries = []
    for job in records.values():
        report = job.get("report") or {}
        timestamp = report.get("timestamp") or job.get("submitted_at")
        try:
            timestamp = datetime.fromisoformat(timestamp).astimezone(timezone.utc).isoformat() if timestamp else None
        except (TypeError, ValueError):
            timestamp = None
        summaries.append({
            "job_id": job["job_id"], "status": job["status"], "regulation": "GDPR",
            "company_name": job.get("company_name"), "policy_name": job.get("policy_name"),
            "timestamp": timestamp,
            "overall_score": report.get("overall_score"), "statistics": report.get("statistics"),
            "score_provisional": report.get("overall_score") is not None,
            "result_ready": job.get("result") is not None, "report_ready": job.get("report_ready", False),
        })
    return {"assessments": sorted(summaries, key=lambda row: row.get("timestamp") or "", reverse=True)}


@router.get("/system")
def system() -> dict:
    from app.compliance.judge import shared_endpoint_pool

    settings = get_settings()
    configured = {
        "groq": (bool((settings.GROQ_API_KEYS or settings.GROQ_API_KEY) and settings.GROQ_MODEL), settings.GROQ_MODEL),
        "gemini": (bool(settings.GEMINI_API_KEY and settings.GEMINI_MODEL), settings.GEMINI_MODEL),
        "nvidia": (bool(settings.NVIDIA_NIM_API_KEYS and settings.NVIDIA_NIM_MODEL), settings.NVIDIA_NIM_MODEL),
    }
    metrics = shared_endpoint_pool().metrics() if shared_endpoint_pool.cache_info().currsize else {}
    return {
        "status": "ok", "workers": settings.analysis_workers, "batch_size": settings.RAG_BATCH_SIZE,
        "max_upload_bytes": settings.MAX_UPLOAD_BYTES, "embedding_dimension": settings.EMBEDDING_DIMENSION,
        "query_cache": settings.RAG_QUERY_CACHE,
        "providers": [
            {"id": name, "configured": enabled, "model": model or None,
             "selected": settings.LLM_PROVIDER in ("", "auto", name), "metrics": metrics.get(name)}
            for name, (enabled, model) in configured.items()
        ],
    }


@router.get("/regulations")
def regulations() -> dict:
    kb = get_knowledge_base()
    return {"regulations": [
        {"id": "gdpr", "available": True, "articles": kb.article_count(), "obligations": kb.obligation_count()},
        {"id": "hipaa", "available": False},
        {"id": "rbi", "available": False},
    ]}


@router.get("/regulations/gdpr")
def gdpr_library() -> dict:
    kb = get_knowledge_base()
    return {"articles": [
        {"number": article.article_number, "title": article.article_name,
         "groups": len(article.requirement_groups),
         "obligations": sum(len(group.obligations) for group in article.requirement_groups)}
        for article in kb.get_all_articles()
    ]}
