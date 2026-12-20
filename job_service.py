"""Background job runner for ReqVerify analysis, NLI conflict verification, and semantic duplicate search."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import threading
import time
import uuid
from typing import Any, Dict, List, Optional
from sqlalchemy import select

from analysis_service import add_semantic_duplicates, analyze_requirements
from conflict_detector import detailed_conflict_detection_with_meta
from config import DUPLICATE_SIMILARITY_DEFAULT
from database import Analysis, ConflictPair, DuplicatePair, Job, SessionLocal, save_analysis_to_db
from nlp_loader import ensure_warmup_started, get_models_status
from quality_scorer import score_breakdown
from traceability_service import sync_automatic_trace_links

LOGGER = logging.getLogger(__name__)

# Single background worker to prevent resource exhaustion and contention on local models
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reqverify_worker")
_NLI_LOCK = threading.Lock()
_PENDING_NLI_ANALYSES: set[int] = set()


def is_nli_pending(analysis_id: Optional[int]) -> bool:
    if not analysis_id:
        return False
    with _NLI_LOCK:
        return analysis_id in _PENDING_NLI_ANALYSES


def _wait_for_core_models(job_id: str, max_wait_seconds: float = 300.0) -> None:
    """Wait until spaCy + embedding models are ready, updating job stage with real elapsed/estimate."""
    ensure_warmup_started()
    deadline = time.time() + max_wait_seconds
    while True:
        st = get_models_status()
        if st.get("core_ready"):
            return
        if st.get("error"):
            raise RuntimeError(f"Model initialization failed: {st['error']}")
        if time.time() >= deadline:
            LOGGER.warning("Model warm-up still running after %.0fs; continuing with lazy load.", max_wait_seconds)
            return
        db = SessionLocal()
        try:
            job = db.get(Job, job_id)
            if job:
                job.stage = "Loading AI models..."
                job.progress = 5
                db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()
        time.sleep(0.25)


def _run_background_nli(analysis_id: int, project_id: int, requirements: List[str]) -> None:
    """Run NLI conflict verification in background and merge any new conflicts into SQLite."""
    try:
        # Wait briefly if NLI model is still finishing startup warm-up
        for _ in range(360):
            st = get_models_status()
            if st.get("nli_ready") or st.get("all_ready"):
                break
            time.sleep(0.5)

        conflicts, meta = detailed_conflict_detection_with_meta(
            requirements,
            enable_nli=True,
        )
        db = SessionLocal()
        try:
            db_analysis = db.get(Analysis, analysis_id)
            if not db_analysis:
                return
            existing_pairs = {
                (cp.first_req_id, cp.second_req_id): cp
                for cp in db.query(ConflictPair).filter_by(analysis_id=analysis_id).all()
            }
            updated = False
            for c in conflicts:
                f_id = c.first_req_id
                s_id = c.second_req_id
                if (f_id, s_id) in existing_pairs:
                    cp = existing_pairs[(f_id, s_id)]
                    if cp.conflict_type != c.conflict_type:
                        cp.conflict_type = c.conflict_type
                        cp.probability = c.probability
                        updated = True
                else:
                    db.add(ConflictPair(
                        analysis_id=analysis_id,
                        first_req_id=f_id,
                        second_req_id=s_id,
                        first_text=c.first_text,
                        second_text=c.second_text,
                        category=c.category,
                        conflict_type=c.conflict_type,
                        evidence=c.evidence,
                        explanation=c.explanation,
                        probability=c.probability,
                        user_decision="pending",
                    ))
                    updated = True

            stats = db_analysis.summary_stats
            stats["conflict_meta"] = meta
            if updated:
                scoring = score_breakdown(requirements, conflict_pairs=conflicts)
                stats["average_score"] = scoring.get("final_score", scoring.get("batch_score", 0.0))
            db_analysis.summary_stats_json = json.dumps(stats)

            sync_automatic_trace_links(
                db,
                project_id,
                {
                    "conflicts": [
                        {
                            "first_id": c.first_id,
                            "second_id": c.second_id,
                            "first_req_id": c.first_req_id,
                            "second_req_id": c.second_req_id,
                            "category": c.category,
                            "conflict_type": c.conflict_type,
                            "evidence": c.evidence,
                        }
                        for c in conflicts
                    ],
                },
            )
            db.commit()
        except Exception:
            db.rollback()
            LOGGER.exception("Background NLI merge failed for analysis_id=%d", analysis_id)
        finally:
            db.close()
    finally:
        with _NLI_LOCK:
            _PENDING_NLI_ANALYSES.discard(analysis_id)


def get_active_job_for_project(project_id: int) -> Optional[Job]:
    """Return an active (queued or running) job for a project, expiring stale jobs >10 min old."""
    db = SessionLocal()
    try:
        stmt = (
            select(Job)
            .where(
                Job.project_id == project_id,
                Job.status.in_(["queued", "running"]),
            )
            .order_by(Job.created_at.desc())
        )
        jobs = db.scalars(stmt).all()
        now = datetime.now(timezone.utc)
        for job in jobs:
            created = job.created_at
            if created and created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if created and (now - created).total_seconds() > 600:
                job.status = "failed"
                job.stage = "Expired"
                job.error = "Previous job timed out."
                job.completed_at = now
                db.commit()
                continue
            return job
        return None
    finally:
        db.close()


def _run_analysis_task(
    job_id: str,
    user_id: int,
    project_id: int,
    requirements: List[Any],
    semantic_threshold: Optional[float] = None,
) -> None:
    """Wait for core models if needed, run rules + exact duplicates immediately, then spawn NLI."""
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if not job:
            LOGGER.error("Job %s not found in database", job_id)
            return

        _wait_for_core_models(job_id)

        job = db.get(Job, job_id)
        job.status = "running"
        job.stage = f"Checking {len(requirements)} requirements..."
        job.progress = 20
        db.commit()

        def _update_stage(stage_msg: str, pct: int) -> None:
            try:
                j = db.get(Job, job_id)
                if j:
                    j.stage = stage_msg
                    j.progress = pct
                    db.commit()
            except Exception:
                db.rollback()

        threshold = semantic_threshold if semantic_threshold is not None else DUPLICATE_SIMILARITY_DEFAULT
        run_sem = bool(get_models_status().get("core_ready"))
        analysis_data = analyze_requirements(
            requirements,
            run_semantic=run_sem,
            semantic_threshold=threshold,
            enable_nli=False,
            progress_cb=_update_stage,
        )

        _update_stage("Saving results and traceability links...", 92)
        db_analysis = save_analysis_to_db(
            db,
            user_id=user_id,
            project_id=project_id,
            analysis_data=analysis_data,
        )
        sync_automatic_trace_links(db, project_id, analysis_data)
        db.commit()

        raw_texts = [r["text"] for r in analysis_data.get("requirements", [])]
        if len(raw_texts) >= 2:
            with _NLI_LOCK:
                _PENDING_NLI_ANALYSES.add(db_analysis.id)
            threading.Thread(
                target=_run_background_nli,
                args=(db_analysis.id, project_id, raw_texts),
                daemon=True,
                name=f"nli_bg_{db_analysis.id}",
            ).start()

        job = db.get(Job, job_id)
        if job:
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
            db.rollback()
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


def _run_duplicate_search_task(
    job_id: str,
    project_id: int,
    analysis_id: int,
    threshold: float,
) -> None:
    """Queueable background semantic duplicate search task for /duplicates."""
    db = SessionLocal()
    try:
        _wait_for_core_models(job_id)

        job = db.get(Job, job_id)
        if job:
            job.status = "running"
            job.stage = "Computing semantic similarity embeddings..."
            job.progress = 50
            db.commit()

        db_analysis = db.get(Analysis, analysis_id)
        if not db_analysis:
            raise RuntimeError("Analysis not found.")

        from database import load_analysis_from_db
        analysis = load_analysis_from_db(db, analysis_id)
        requirements = [r["text"] for r in analysis.get("requirements", [])]
        add_semantic_duplicates(analysis, requirements, threshold)

        db.query(DuplicatePair).filter_by(
            analysis_id=analysis_id,
            duplicate_type="semantic",
        ).delete()
        for sdup in (analysis.get("semantic_duplicates") or []):
            db.add(DuplicatePair(
                analysis_id=analysis_id,
                first_req_id=sdup.get("first_req_id", f"REQ-{int(sdup.get('first_id', 0)):03d}"),
                second_req_id=sdup.get("second_req_id", f"REQ-{int(sdup.get('second_id', 0)):03d}"),
                first_text=sdup.get("first_text", ""),
                second_text=sdup.get("second_text", ""),
                duplicate_type="semantic",
                similarity_score=float(sdup.get("similarity_score", sdup.get("similarity", 0.0))),
                decision=sdup.get("decision", "Potential Duplicate"),
                reason=sdup.get("reason", ""),
                user_decision=sdup.get("user_decision", "pending"),
            ))
        stats = db_analysis.summary_stats
        stats["semantic_threshold"] = threshold
        stats["duplicate_groups"] = analysis.get("duplicate_groups", {})
        db_analysis.summary_stats_json = json.dumps(stats)
        sync_automatic_trace_links(db, project_id, analysis)
        db.commit()

        job = db.get(Job, job_id)
        if job:
            job.status = "completed"
            job.stage = "Completed"
            job.progress = 100
            job.result_id = analysis_id
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
    except Exception as exc:
        LOGGER.exception("Duplicate search job %s failed: %s", job_id, exc)
        db.rollback()
        job = db.get(Job, job_id)
        if job:
            job.status = "failed"
            job.stage = "Failed"
            job.error = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()


def submit_analysis_job(
    user_id: int,
    project_id: int,
    requirements: List[Any],
    semantic_threshold: Optional[float] = None,
) -> str:
    """Create a new job record and enqueue it for background execution (waits if models loading)."""
    active = get_active_job_for_project(project_id)
    if active:
        raise RuntimeError(
            f"An analysis job ({active.id[:8]}) is already running for this project. Please wait for it to finish."
        )

    st = get_models_status()
    initial_stage = (
        f"Queued ({len(requirements)} requirements)"
        if st.get("core_ready")
        else "Analysis in progress. Waiting for models to finish loading."
    )

    job_id = str(uuid.uuid4())
    db = SessionLocal()
    try:
        job = Job(
            id=job_id,
            project_id=project_id,
            status="queued",
            stage=initial_stage,
            progress=0,
        )
        db.add(job)
        db.commit()
    finally:
        db.close()

    _EXECUTOR.submit(_run_analysis_task, job_id, user_id, project_id, requirements, semantic_threshold)
    return job_id


def submit_duplicate_search_job(
    project_id: int,
    analysis_id: int,
    threshold: float,
) -> str:
    """Enqueue semantic duplicate search so it runs immediately or waits for models."""
    st = get_models_status()
    initial_stage = (
        "Searching for similar requirements..."
        if st.get("core_ready")
        else "Analysis in progress. Waiting for models to finish loading."
    )
    job_id = str(uuid.uuid4())
    db = SessionLocal()
    try:
        job = Job(
            id=job_id,
            project_id=project_id,
            status="queued",
            stage=initial_stage,
            progress=0,
        )
        db.add(job)
        db.commit()
    finally:
        db.close()

    _EXECUTOR.submit(_run_duplicate_search_task, job_id, project_id, analysis_id, threshold)
    return job_id


def get_job_status(job_id: str, user_id: Optional[int] = None) -> Optional[Dict]:
    """Return current status dict for a job."""
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if not job:
            return None
        return {
            "job_id": job.id,
            "status": job.status,
            "stage": job.stage,
            "progress": job.progress,
            "result_id": job.result_id,
            "error": job.error,
        }
    finally:
        db.close()
