"""Background job runner for ReqVerify analysis tasks."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import logging
import uuid
from typing import Dict, List, Optional

from database import Analysis, Job, Project, SessionLocal, get_or_create_default_project, save_analysis_to_db
from analysis_service import analyze_requirements, add_semantic_duplicates

LOGGER = logging.getLogger(__name__)

# Single background worker to prevent resource exhaustion and contention on local models
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reqverify_worker")


def _run_analysis_task(job_id: str, user_id: int, project_id: int, requirements: List[str], semantic_threshold: Optional[float] = None) -> None:
    """Execute analysis pipeline in background worker and update job state."""
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if not job:
            LOGGER.error("Job %s not found in database", job_id)
            return

        job.status = "running"
        job.stage = "Initializing NLP pipeline and parsing text"
        job.progress = 15
        db.commit()

        LOGGER.info("Starting background analysis for job %s (%d requirements)", job_id, len(requirements))
        
        # Stage 1: Validation, classification, and exact duplicate detection
        job.stage = "Classifying requirements and detecting rule issues"
        job.progress = 40
        db.commit()
        
        analysis_data = analyze_requirements(requirements)

        # Stage 2: Semantic duplicate detection if requested
        if semantic_threshold is not None and semantic_threshold > 0:
            job.stage = "Calculating semantic embeddings and matrix similarities"
            job.progress = 75
            db.commit()
            add_semantic_duplicates(analysis_data, requirements, threshold=semantic_threshold)

        job.stage = "Persisting results to database"
        job.progress = 90
        db.commit()

        # Stage 3: Persistence
        db_analysis = save_analysis_to_db(db, user_id=user_id, project_id=project_id, analysis_data=analysis_data)
        
        job.status = "completed"
        job.stage = "Completed"
        job.progress = 100
        job.result_id = db_analysis.id
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        LOGGER.info("Job %s completed successfully: analysis_id=%d", job_id, db_analysis.id)

    except Exception as exc:
        LOGGER.exception("Job %s failed with exception: %s", job_id, exc)
        try:
            job = db.get(Job, job_id)
            if job:
                job.status = "failed"
                job.stage = "Failed"
                job.error = str(exc)
                job.completed_at = datetime.now(timezone.utc)
                db.commit()
        except Exception:
            LOGGER.exception("Failed to update job status to failed for %s", job_id)
    finally:
        db.close()


def submit_analysis_job(user_id: int, project_id: int, requirements: List[str], semantic_threshold: Optional[float] = None) -> str:
    """Create a new job record and enqueue it for background execution."""
    job_id = str(uuid.uuid4())
    db = SessionLocal()
    try:
        job = Job(
            id=job_id,
            project_id=project_id,
            status="queued",
            stage="Queued for analysis",
            progress=0,
        )
        db.add(job)
        db.commit()
    finally:
        db.close()

    _EXECUTOR.submit(_run_analysis_task, job_id, user_id, project_id, requirements, semantic_threshold)
    return job_id


def get_job_status(job_id: str, user_id: Optional[int] = None) -> Optional[Dict]:
    """Retrieve current job status and progress."""
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if not job:
            return None
        if user_id is not None:
            project = db.get(Project, job.project_id)
            if not project or project.owner_id != user_id:
                return None

        return {
            "job_id": job.id,
            "status": job.status,
            "stage": job.stage,
            "progress": job.progress,
            "error": job.error,
            "result_id": job.result_id,
            "created_at": job.created_at.isoformat() if job.created_at else None,
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        }
    finally:
        db.close()
