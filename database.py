"""SQLAlchemy 2.x persistence models and engine for ReqVerify."""

from datetime import datetime, timezone
import json
import os
from typing import Any, List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    select,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    scoped_session,
    sessionmaker,
)

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///reqverify.db")

engine = create_engine(
    DATABASE_URL,
    echo=False,
    connect_args={"check_same_thread": False, "timeout": 30} if DATABASE_URL.startswith("sqlite") else {},
)

if DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.close()

SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))


class Base(DeclarativeBase):
    """Base declarative class for ReqVerify."""
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    projects: Mapped[List["Project"]] = relationship(
        "Project", back_populates="owner", cascade="all, delete-orphan"
    )


class LoginAttempt(Base):
    __tablename__ = "login_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    identity: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    locked_until: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    owner_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc)
    )

    owner: Mapped["User"] = relationship("User", back_populates="projects")
    analyses: Mapped[List["Analysis"]] = relationship(
        "Analysis", back_populates="project", cascade="all, delete-orphan", order_by="desc(Analysis.created_at)"
    )
    trace_links: Mapped[List["TraceLink"]] = relationship(
        "TraceLink", back_populates="project", cascade="all, delete-orphan"
    )


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    batch_score: Mapped[float] = mapped_column(Float, default=0.0)
    grade: Mapped[str] = mapped_column(String(5), default="F")
    clarity_mean: Mapped[float] = mapped_column(Float, default=0.0)
    completeness_mean: Mapped[float] = mapped_column(Float, default=0.0)
    testability_mean: Mapped[float] = mapped_column(Float, default=0.0)
    atomicity_mean: Mapped[float] = mapped_column(Float, default=0.0)
    uniqueness_mean: Mapped[float] = mapped_column(Float, default=0.0)
    consistency_mean: Mapped[float] = mapped_column(Float, default=0.0)
    summary_stats_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    timings_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    project: Mapped["Project"] = relationship("Project", back_populates="analyses")
    requirements: Mapped[List["Requirement"]] = relationship(
        "Requirement", back_populates="analysis", cascade="all, delete-orphan"
    )
    duplicate_pairs: Mapped[List["DuplicatePair"]] = relationship(
        "DuplicatePair", back_populates="analysis", cascade="all, delete-orphan"
    )
    conflict_pairs: Mapped[List["ConflictPair"]] = relationship(
        "ConflictPair", back_populates="analysis", cascade="all, delete-orphan"
    )

    @property
    def summary_stats(self) -> dict:
        if self.summary_stats_json:
            try:
                return json.loads(self.summary_stats_json)
            except Exception:
                return {}
        return {}

    @summary_stats.setter
    def summary_stats(self, value: dict) -> None:
        self.summary_stats_json = json.dumps(value)

    @property
    def timings(self) -> dict:
        if self.timings_json:
            try:
                return json.loads(self.timings_json)
            except Exception:
                return {}
        return {}

    @timings.setter
    def timings(self, value: dict) -> None:
        self.timings_json = json.dumps(value)


class Requirement(Base):
    __tablename__ = "requirements"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(Integer, ForeignKey("analyses.id"), nullable=False, index=True)
    project_id: Mapped[int] = mapped_column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    req_id: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(50), default="General")
    secondary_categories_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    classification_evidence_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    clarity_score: Mapped[float] = mapped_column(Float, default=100.0)
    completeness_score: Mapped[float] = mapped_column(Float, default=100.0)
    testability_score: Mapped[float] = mapped_column(Float, default=100.0)
    atomicity_score: Mapped[float] = mapped_column(Float, default=100.0)
    uniqueness_score: Mapped[float] = mapped_column(Float, default=100.0)
    consistency_score: Mapped[float] = mapped_column(Float, default=100.0)
    total_score: Mapped[float] = mapped_column(Float, default=100.0)
    grade: Mapped[str] = mapped_column(String(5), default="A")

    source_file: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    source_section: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    source_line: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    analysis: Mapped["Analysis"] = relationship("Analysis", back_populates="requirements")
    issues: Mapped[List["Issue"]] = relationship(
        "Issue", back_populates="requirement", cascade="all, delete-orphan"
    )
    rewrites: Mapped[List["Rewrite"]] = relationship(
        "Rewrite", back_populates="requirement", cascade="all, delete-orphan"
    )


class Issue(Base):
    __tablename__ = "issues"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    requirement_id: Mapped[int] = mapped_column(Integer, ForeignKey("requirements.id"), nullable=False, index=True)
    rule_id: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    issue_type: Mapped[str] = mapped_column(String(100), nullable=False)
    severity: Mapped[str] = mapped_column(String(20), default="medium")
    evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    explanation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    suggestion: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    penalty: Mapped[float] = mapped_column(Float, default=0.0)
    detection_method: Mapped[str] = mapped_column(String(20), default="rule")

    requirement: Mapped["Requirement"] = relationship("Requirement", back_populates="issues")


class DuplicatePair(Base):
    __tablename__ = "duplicate_pairs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(Integer, ForeignKey("analyses.id"), nullable=False, index=True)
    first_req_id: Mapped[str] = mapped_column(String(50), nullable=False)
    second_req_id: Mapped[str] = mapped_column(String(50), nullable=False)
    first_text: Mapped[str] = mapped_column(Text, nullable=False)
    second_text: Mapped[str] = mapped_column(Text, nullable=False)
    duplicate_type: Mapped[str] = mapped_column(String(20), default="exact")  # exact or semantic
    similarity_score: Mapped[float] = mapped_column(Float, default=1.0)
    decision: Mapped[str] = mapped_column(String(100), default="Duplicate")
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    user_decision: Mapped[str] = mapped_column(String(20), default="pending")  # pending, accepted, rejected

    analysis: Mapped["Analysis"] = relationship("Analysis", back_populates="duplicate_pairs")


class ConflictPair(Base):
    __tablename__ = "conflict_pairs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(Integer, ForeignKey("analyses.id"), nullable=False, index=True)
    first_req_id: Mapped[str] = mapped_column(String(50), nullable=False)
    second_req_id: Mapped[str] = mapped_column(String(50), nullable=False)
    first_text: Mapped[str] = mapped_column(Text, nullable=False)
    second_text: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(50), nullable=False)
    evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    explanation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    conflict_type: Mapped[str] = mapped_column(String(20), default="rule")  # rule or nli
    probability: Mapped[float] = mapped_column(Float, default=1.0)
    user_decision: Mapped[str] = mapped_column(String(20), default="pending")  # pending, accepted, rejected

    analysis: Mapped["Analysis"] = relationship("Analysis", back_populates="conflict_pairs")


class TraceLink(Base):
    __tablename__ = "trace_links"
    __table_args__ = (
        UniqueConstraint(
            "project_id",
            "source_req_id",
            "target_req_id",
            "link_type",
            name="uq_trace_link_project_src_tgt_type",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    source_req_id: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    target_req_id: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    link_type: Mapped[str] = mapped_column(String(50), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="proposed")
    rejection_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    project: Mapped["Project"] = relationship("Project", back_populates="trace_links")


# NOTE: TestCase model and BDD/boundary value table removed per Issue 2.
# Existing `test_cases` table (if any) in reqverify.db is preserved as historical backup and never queried.


class Rewrite(Base):
    __tablename__ = "rewrites"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    requirement_id: Mapped[int] = mapped_column(Integer, ForeignKey("requirements.id"), nullable=False, index=True)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    suggested_text: Mapped[str] = mapped_column(Text, nullable=False)
    detected_problems_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    improvements_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    user_status: Mapped[str] = mapped_column(String(20), default="pending")  # pending, accepted, rejected
    revision_number: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    requirement: Mapped["Requirement"] = relationship("Requirement", back_populates="rewrites")


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(50), primary_key=True)  # UUID string
    project_id: Mapped[int] = mapped_column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued, running, completed, failed
    stage: Mapped[str] = mapped_column(String(100), default="Queued")
    progress: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    result_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class EmbeddingsCache(Base):
    __tablename__ = "embeddings_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    vector_bytes: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


class DuplicateRemoval(Base):
    __tablename__ = "duplicate_removals"
    __table_args__ = (
        UniqueConstraint("project_id", "normalized_text", name="uq_dup_removal_proj_norm"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    kept_normalized_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    removed_req_id: Mapped[str] = mapped_column(String(50), nullable=False)
    kept_req_id: Mapped[str] = mapped_column(String(50), nullable=False)
    removed_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


class NLICache(Base):
    __tablename__ = "nli_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    pair_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(30), nullable=False)
    contradiction_prob: Mapped[float] = mapped_column(Float, default=0.0)
    entailment_prob: Mapped[float] = mapped_column(Float, default=0.0)
    neutral_prob: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


class KnownAnalysis(Base):
    __tablename__ = "known_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cache_key: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    rule_version: Mapped[str] = mapped_column(String(40), nullable=False)
    normalised_text: Mapped[str] = mapped_column(Text, nullable=False)
    result_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


def known_analysis_key(normalised_text: str, rule_version: str) -> str:
    import hashlib
    payload = f"{rule_version}::{normalised_text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def get_known_analysis(normalised_text: str, rule_version: str):
    import json as _json
    db = SessionLocal()
    try:
        key = known_analysis_key(normalised_text, rule_version)
        row = db.query(KnownAnalysis).filter_by(cache_key=key).first()
        if row:
            return _json.loads(row.result_json)
    except Exception:
        return None
    finally:
        db.close()
    return None


def save_known_analysis(normalised_text: str, rule_version: str, result: dict) -> None:
    import json as _json
    db = SessionLocal()
    try:
        key = known_analysis_key(normalised_text, rule_version)
        existing = db.query(KnownAnalysis).filter_by(cache_key=key).first()
        payload = _json.dumps(result)
        if existing:
            existing.result_json = payload
        else:
            db.add(KnownAnalysis(
                cache_key=key,
                rule_version=rule_version,
                normalised_text=normalised_text,
                result_json=payload,
            ))
        db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


class DetectorRun(Base):
    __tablename__ = "detector_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(Integer, ForeignKey("analyses.id"), nullable=False, index=True)
    detector_name: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    detector_version: Mapped[str] = mapped_column(String(40), nullable=False, default="1.0.0")
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="ok")
    elapsed_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    dependencies: Mapped[List["DependencyRow"]] = relationship(
        "DependencyRow", back_populates="run", cascade="all, delete-orphan"
    )


class DependencyRow(Base):
    __tablename__ = "dependencies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(Integer, ForeignKey("detector_runs.id"), nullable=False, index=True)
    source_id: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    target_id: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    type: Mapped[str] = mapped_column(String(30), nullable=False)
    method: Mapped[str] = mapped_column(String(40), nullable=False)
    detector_name: Mapped[str] = mapped_column(String(80), nullable=False)
    detector_version: Mapped[str] = mapped_column(String(40), nullable=False, default="1.0.0")
    rule_id: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    evidence_source: Mapped[str] = mapped_column(Text, nullable=False, default="")
    evidence_target: Mapped[str] = mapped_column(Text, nullable=False, default="")

    run: Mapped["DetectorRun"] = relationship("DetectorRun", back_populates="dependencies")


class DetectorCache(Base):
    __tablename__ = "detector_cache"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    result_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


def get_detector_cache(db_session, key: str) -> Optional[dict]:
    row = db_session.get(DetectorCache, key)
    if not row:
        return None
    try:
        return json.loads(row.result_json)
    except Exception:
        return None


def set_detector_cache(db_session, key: str, value: dict) -> None:
    payload = json.dumps(value)
    row = db_session.get(DetectorCache, key)
    if row:
        row.result_json = payload
    else:
        db_session.add(DetectorCache(key=key, result_json=payload))


def init_db():
    """Create all tables in the database if they do not exist and apply safe schema updates."""
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        for ddl in (
            "ALTER TABLE trace_links ADD COLUMN description TEXT",
            "ALTER TABLE trace_links ADD COLUMN status VARCHAR(20) DEFAULT 'proposed'",
            "ALTER TABLE trace_links ADD COLUMN rejection_reason TEXT",
            "ALTER TABLE requirements ADD COLUMN source_file VARCHAR(255)",
            "ALTER TABLE requirements ADD COLUMN source_section VARCHAR(255)",
            "ALTER TABLE requirements ADD COLUMN source_line INTEGER",
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_trace_link_project_src_tgt_type ON trace_links (project_id, source_req_id, target_req_id, link_type)",
            "CREATE INDEX IF NOT EXISTS ix_req_project_active ON requirements (project_id, is_active)",
            "CREATE INDEX IF NOT EXISTS ix_trace_project_type ON trace_links (project_id, link_type)",
            "CREATE INDEX IF NOT EXISTS ix_dep_run_type ON dependencies (run_id, type)",
        ):
            try:
                conn.execute(text(ddl))
            except Exception:
                pass


def get_or_create_default_project(db_session, user_id: int) -> Project:
    """Retrieve existing default project or create one for the user."""
    project = db_session.execute(
        select(Project).where(Project.owner_id == user_id).order_by(Project.id.asc())
    ).scalars().first()
    if not project:
        project = Project(
            owner_id=user_id,
            name="Default Project",
            description="Default requirements validation workspace.",
        )
        db_session.add(project)
        db_session.commit()
        db_session.refresh(project)
    return project


def save_analysis_to_db(db_session, user_id: int, project_id: int, analysis_data: dict) -> Analysis:
    """Persist complete analysis data to the database."""
    score_info = analysis_data.get("score", {}) if isinstance(analysis_data.get("score"), dict) else {}
    dim_means = score_info.get("dimension_scores", {})
    summary = dict(analysis_data.get("summary_stats", {}))
    summary.update({
        "total_penalty": score_info.get("total_penalty", 0),
        "duplicate_penalty": score_info.get("duplicate_penalty", 0),
        "conflict_penalty": score_info.get("conflict_penalty", 0),
        "penalties": score_info.get("penalties", []),
        "note": score_info.get("note", ""),
        "conflict_meta": analysis_data.get("conflict_meta", {}),
        "duplicate_groups": analysis_data.get("duplicate_groups", {}),
        "split_parents": analysis_data.get("split_parents", []),
        "semantic_threshold": analysis_data.get("semantic_threshold"),
        "dependencies": analysis_data.get("dependencies", {}),
    })
    analysis = Analysis(
        project_id=project_id,
        batch_score=float(score_info.get("batch_score", score_info.get("final_score", analysis_data.get("batch_score", 0.0)))),
        grade=str(score_info.get("grade", analysis_data.get("grade", "F"))),
        clarity_mean=float(dim_means.get("clarity", summary.get("clarity_mean", 100.0))),
        completeness_mean=float(dim_means.get("completeness", summary.get("completeness_mean", 100.0))),
        testability_mean=float(dim_means.get("testability", summary.get("testability_mean", 100.0))),
        atomicity_mean=float(dim_means.get("atomicity", summary.get("atomicity_mean", 100.0))),
        uniqueness_mean=float(dim_means.get("uniqueness", summary.get("uniqueness_mean", 100.0))),
        consistency_mean=float(dim_means.get("consistency", summary.get("consistency_mean", 100.0))),
        summary_stats_json=json.dumps(summary),
        timings_json=json.dumps(analysis_data.get("timings", {})),
    )
    db_session.add(analysis)
    db_session.flush()

    removals = db_session.scalars(
        select(DuplicateRemoval).where(DuplicateRemoval.project_id == project_id)
    ).all()
    removal_by_norm = {r.normalized_text: r for r in removals}
    seen_exact_kept: dict[str, int] = {}

    req_id_to_db_id = {}
    active_scores: list[float] = []
    for req in analysis_data.get("requirements", []):
        dims = req.get("dimension_scores", {})
        raw_text = req.get("text", "")
        norm_key = " ".join(raw_text.strip().casefold().split())
        is_active = True
        rem = removal_by_norm.get(norm_key)
        if rem is not None:
            if rem.kept_normalized_text == norm_key:
                count = seen_exact_kept.get(norm_key, 0)
                seen_exact_kept[norm_key] = count + 1
                if count >= 1:
                    is_active = False
            else:
                is_active = False
        req_total_score = float(req.get("score", req.get("total_score", 100.0)))
        if is_active:
            active_scores.append(req_total_score)

        db_req = Requirement(
            analysis_id=analysis.id,
            project_id=project_id,
            req_id=req.get("id", ""),
            text=raw_text,
            normalized_text=norm_key,
            category=req.get("category", "General"),
            secondary_categories_json=json.dumps(req.get("secondary_categories", [])),
            classification_evidence_json=json.dumps(req.get("classification_evidence", {})),
            clarity_score=float(dims.get("clarity", req.get("clarity_score", 100.0))),
            completeness_score=float(dims.get("completeness", req.get("completeness_score", 100.0))),
            testability_score=float(dims.get("testability", req.get("testability_score", 100.0))),
            atomicity_score=float(dims.get("atomicity", req.get("atomicity_score", 100.0))),
            uniqueness_score=float(dims.get("uniqueness", req.get("uniqueness_score", 100.0))),
            consistency_score=float(dims.get("consistency", req.get("consistency_score", 100.0))),
            total_score=req_total_score,
            grade=req.get("grade", "A"),
            source_file=req.get("source_file"),
            source_section=req.get("source_section"),
            source_line=req.get("source_line"),
            is_active=is_active,
        )
        db_session.add(db_req)
        db_session.flush()
        req_id_to_db_id[req.get("id")] = db_req.id

        for issue in req.get("issues", []):
            db_issue = Issue(
                requirement_id=db_req.id,
                rule_id=issue.get("rule_id", "AMB-01"),
                issue_type=issue.get("issue_type", issue.get("type", "Ambiguity")),
                severity=issue.get("severity", "medium"),
                evidence=issue.get("evidence", ""),
                explanation=issue.get("explanation", ""),
                suggestion=issue.get("suggestion", ""),
                penalty=float(issue.get("penalty", 0.0)),
                detection_method=issue.get("detection_method", "rule"),
            )
            db_session.add(db_issue)

    # Persist exact duplicates
    for dup in analysis_data.get("exact_duplicates", []):
        db_dup = DuplicatePair(
            analysis_id=analysis.id,
            first_req_id=dup.get("first_req_id", dup.get("req1", "")),
            second_req_id=dup.get("second_req_id", dup.get("req2", "")),
            first_text=dup.get("first_text", dup.get("text1", "")),
            second_text=dup.get("second_text", dup.get("text2", "")),
            duplicate_type="exact",
            similarity_score=1.0,
            decision=dup.get("decision", "Exact Duplicate"),
            reason=dup.get("reason", "Normalized text is identical"),
            user_decision="accepted",
        )
        db_session.add(db_dup)

    # Persist semantic duplicates
    semantic_dups = analysis_data.get("semantic_duplicates")
    if semantic_dups and isinstance(semantic_dups, list):
        for sdup in semantic_dups:
            db_dup = DuplicatePair(
                analysis_id=analysis.id,
                first_req_id=sdup.get("first_req_id", sdup.get("req1", "")),
                second_req_id=sdup.get("second_req_id", sdup.get("req2", "")),
                first_text=sdup.get("first_text", sdup.get("text1", "")),
                second_text=sdup.get("second_text", sdup.get("text2", "")),
                duplicate_type="semantic",
                similarity_score=float(sdup.get("similarity_score", sdup.get("similarity", 0.0))),
                decision=sdup.get("decision", "Potential Duplicate"),
                reason=sdup.get("reason", ""),
                user_decision=sdup.get("user_decision", "pending"),
            )
            db_session.add(db_dup)

    # Persist conflicts
    for cnf in analysis_data.get("conflicts", []):
        db_cnf = ConflictPair(
            analysis_id=analysis.id,
            first_req_id=cnf.get("first_req_id", cnf.get("req1", "")),
            second_req_id=cnf.get("second_req_id", cnf.get("req2", "")),
            first_text=cnf.get("first_text", cnf.get("text1", "")),
            second_text=cnf.get("second_text", cnf.get("text2", "")),
            category=cnf.get("category", "General"),
            evidence=cnf.get("evidence", ""),
            explanation=cnf.get("explanation", ""),
            conflict_type=cnf.get("conflict_type", "rule"),
            probability=float(cnf.get("probability", 1.0)),
            user_decision="pending",
        )
        db_session.add(db_cnf)

    if active_scores:
        analysis.batch_score = round(sum(active_scores) / len(active_scores), 1)
    db_session.flush()

    for run_info in analysis_data.get("detector_results", []):
        run_row = DetectorRun(
            analysis_id=analysis.id,
            detector_name=str(run_info.get("detector_name", "")),
            detector_version=str(run_info.get("detector_version", "1.0.0")),
            config_hash=str(run_info.get("config_hash", "")),
            status=str(run_info.get("status", "ok")),
            elapsed_ms=float(run_info.get("elapsed_ms", 0.0)),
            error=run_info.get("error"),
        )
        db_session.add(run_row)
        db_session.flush()
        for dep in run_info.get("dependencies", []):
            db_session.add(
                DependencyRow(
                    run_id=run_row.id,
                    source_id=str(dep.get("source_id", "")),
                    target_id=str(dep.get("target_id", "")),
                    type=str(dep.get("type", "mandatory")),
                    method=str(dep.get("method", "rule")),
                    detector_name=str(dep.get("detector_name", run_row.detector_name)),
                    detector_version=str(dep.get("detector_version", run_row.detector_version)),
                    rule_id=dep.get("rule_id"),
                    confidence=dep.get("confidence"),
                    evidence_source=str(dep.get("evidence_source", "")),
                    evidence_target=str(dep.get("evidence_target", "")),
                )
            )

    db_session.commit()
    return analysis


def load_analysis_from_db(db_session, analysis_id: int, user_id: Optional[int] = None) -> Optional[dict]:
    """Retrieve full analysis dictionary from database."""
    analysis = db_session.get(Analysis, analysis_id)
    if not analysis:
        return None
    if user_id is not None and analysis.project.owner_id != user_id:
        return None

    all_requirements = []
    removed_duplicates = []
    removals_by_norm = {
        r.normalized_text: r
        for r in db_session.scalars(
            select(DuplicateRemoval).where(DuplicateRemoval.project_id == analysis.project_id)
        ).all()
    }
    for req in analysis.requirements:
        issues = []
        for issue in req.issues:
            issues.append({
                "rule_id": issue.rule_id,
                "type": issue.issue_type,
                "issue_type": issue.issue_type,
                "severity": issue.severity,
                "evidence": issue.evidence or "",
                "explanation": issue.explanation or "",
                "suggestion": issue.suggestion or "",
                "penalty": issue.penalty,
                "detection_method": issue.detection_method,
            })
        cls_label = f"{req.category} Requirement" if not req.category.endswith("Requirement") else req.category
        from quality_scorer import determine_requirement_status
        from config import PENALTY_WEIGHTS
        penalties_detail = []
        for iss in issues:
            rid = iss.get("rule_id")
            itype = iss.get("issue_type", "Issue")
            pts = PENALTY_WEIGHTS.get(itype, PENALTY_WEIGHTS.get(rid, 2))
            penalties_detail.append({
                "rule_id": rid or "RULE",
                "rule_name": itype,
                "severity": iss.get("severity", "medium"),
                "reason": iss.get("explanation", ""),
                "evidence": iss.get("evidence", ""),
                "points_lost": pts,
                "suggestion": iss.get("suggestion", ""),
            })
        req_conflicts = [
            c for c in analysis.conflict_pairs
            if c.user_decision != "rejected" and req.req_id in {c.first_req_id, c.second_req_id}
        ]
        status_label = determine_requirement_status(
            issues,
            has_conflict=bool(req_conflicts),
            score=req.total_score,
        )
        improvement_tip = (
            penalties_detail[0]["suggestion"]
            if penalties_detail and penalties_detail[0]["suggestion"]
            else "No issues found."
        )
        req_dict = {
            "id": req.req_id,
            "text": req.text,
            "normalized_text": req.normalized_text,
            "category": req.category,
            "classification": cls_label,
            "secondary_categories": json.loads(req.secondary_categories_json) if req.secondary_categories_json else [],
            "classification_evidence": json.loads(req.classification_evidence_json) if req.classification_evidence_json else {},
            "score": req.total_score,
            "total_score": req.total_score,
            "grade": req.grade,
            "status": status_label,
            "penalties_detail": penalties_detail,
            "improvement_tip": improvement_tip,
            "status_note": status_label,
            "source_file": req.source_file,
            "source_section": req.source_section,
            "source_line": req.source_line,
            "is_active": bool(req.is_active),
            "issues": issues,
        }
        if req.is_active:
            all_requirements.append(req_dict)
        else:
            rem_meta = removals_by_norm.get(req.normalized_text)
            removed_duplicates.append({
                "id": req.req_id,
                "text": req.text,
                "kept_req_id": rem_meta.kept_req_id if rem_meta else "",
                "removed_at": (
                    rem_meta.removed_at.strftime("%Y-%m-%d %H:%M")
                    if rem_meta and rem_meta.removed_at
                    else ""
                ),
            })
    requirements = all_requirements

    def _extract_id_int(val, fallback_idx=1):
        try:
            val_str = str(val).strip()
            if "REQ-" in val_str:
                return int(val_str.split("REQ-")[-1])
            return int(val_str)
        except Exception:
            return fallback_idx

    exact_duplicates = []
    semantic_duplicates = []
    for idx, dup in enumerate(analysis.duplicate_pairs, start=1):
        f_id = _extract_id_int(dup.first_req_id, idx)
        s_id = _extract_id_int(dup.second_req_id, idx + 1)
        dup_dict = {
            "first_id": f_id,
            "second_id": s_id,
            "first_req_id": dup.first_req_id,
            "second_req_id": dup.second_req_id,
            "first_text": dup.first_text,
            "second_text": dup.second_text,
            "req1": dup.first_req_id,
            "req2": dup.second_req_id,
            "text1": dup.first_text,
            "text2": dup.second_text,
            "similarity_score": dup.similarity_score,
            "similarity": dup.similarity_score,
            "decision": dup.decision,
            "reason": dup.reason or "",
            "user_decision": dup.user_decision,
        }
        if dup.duplicate_type == "exact":
            exact_duplicates.append(dup_dict)
        else:
            semantic_duplicates.append(dup_dict)

    conflicts = []
    for idx, cnf in enumerate(analysis.conflict_pairs, start=1):
        f_id = _extract_id_int(cnf.first_req_id, idx)
        s_id = _extract_id_int(cnf.second_req_id, idx + 1)
        conflicts.append({
            "first_id": f_id,
            "second_id": s_id,
            "first_req_id": cnf.first_req_id,
            "second_req_id": cnf.second_req_id,
            "first_text": cnf.first_text,
            "second_text": cnf.second_text,
            "req1": cnf.first_req_id,
            "req2": cnf.second_req_id,
            "text1": cnf.first_text,
            "text2": cnf.second_text,
            "category": cnf.category,
            "evidence": cnf.evidence or "",
            "explanation": cnf.explanation or "",
            "conflict_type": cnf.conflict_type,
            "probability": cnf.probability,
            "user_decision": cnf.user_decision,
        })

    category_counts = {}
    issue_counts = {}
    severity_counts = {}
    for r in requirements:
        cat = r["category"]
        category_counts[cat] = category_counts.get(cat, 0) + 1
        for issue in r["issues"]:
            iname = issue["issue_type"]
            issue_counts[iname] = issue_counts.get(iname, 0) + 1
            sev = issue["severity"]
            severity_counts[sev] = severity_counts.get(sev, 0) + 1

    summary = analysis.summary_stats or {}
    active_ids = {r["id"] for r in requirements}
    active_batch_score = (
        round(sum(r["score"] for r in requirements) / len(requirements), 1)
        if requirements
        else 0.0
    )
    raw_groups = summary.get("duplicate_groups", {}) or {}
    filtered_groups = dict(raw_groups)
    for gkey in ("same_requirement", "same_meaning"):
        if gkey in filtered_groups and isinstance(filtered_groups[gkey], list):
            filtered_groups[gkey] = [
                m for m in filtered_groups[gkey]
                if (m.get("first_req_id") or f"REQ-{int(m.get('first_id', 0)):03d}") in active_ids
                and (m.get("second_req_id") or f"REQ-{int(m.get('second_id', 0)):03d}") in active_ids
            ]
    active_exact = [
        m for m in exact_duplicates
        if m.get("first_req_id") in active_ids and m.get("second_req_id") in active_ids
    ]
    active_semantic = [
        m for m in semantic_duplicates
        if m.get("first_req_id") in active_ids and m.get("second_req_id") in active_ids
    ]
    return {
        "analysis_id": analysis.id,
        "batch_score": active_batch_score,
        "grade": analysis.grade,
        "summary_stats": summary,
        "timings": analysis.timings,
        "requirements": requirements,
        "removed_duplicates": removed_duplicates,
        "split_parents": summary.get("split_parents", []),
        "exact_duplicates": active_exact,
        "semantic_duplicates": active_semantic if active_semantic else None,
        "duplicate_groups": filtered_groups,
        "semantic_threshold": summary.get("semantic_threshold"),
        "conflicts": conflicts,
        "conflict_meta": summary.get("conflict_meta", {}),
        "dependencies": summary.get("dependencies", {}),
        "category_counts": category_counts,
        "issue_counts": issue_counts,
        "severity_counts": severity_counts,
        "score": {
            "initial_score": 100,
            "final_score": active_batch_score,
            "batch_score": active_batch_score,
            "grade": analysis.grade,
            "penalties": summary.get("penalties", []),
            "duplicate_penalty": summary.get("duplicate_penalty", len(active_exact) * 4),
            "conflict_penalty": summary.get("conflict_penalty", len(conflicts) * 12),
            "total_penalty": summary.get("total_penalty", max(0.0, 100.0 - active_batch_score)),
            "note": summary.get("note") or "Per-requirement score = max(0, 100 - sum of penalties); batch score = average of requirement scores.",
        },
    }


def remove_duplicate_requirement(
    db_session,
    project_id: int,
    analysis_id: int,
    remove_req_id: str,
    kept_req_id: str,
) -> bool:
    """Mark a duplicate requirement inactive without deleting rows, keyed by normalized text."""
    req = db_session.scalars(
        select(Requirement).where(
            Requirement.analysis_id == analysis_id,
            Requirement.req_id == remove_req_id,
        )
    ).first()
    if not req:
        return False
    kept_req = db_session.scalars(
        select(Requirement).where(
            Requirement.analysis_id == analysis_id,
            Requirement.req_id == kept_req_id,
        )
    ).first()
    kept_norm = kept_req.normalized_text if kept_req else ""
    req.is_active = False

    existing = db_session.scalars(
        select(DuplicateRemoval).where(
            DuplicateRemoval.project_id == project_id,
            DuplicateRemoval.normalized_text == req.normalized_text,
        )
    ).first()
    if existing:
        existing.removed_req_id = remove_req_id
        existing.kept_req_id = kept_req_id
        existing.kept_normalized_text = kept_norm
        existing.removed_at = datetime.now(timezone.utc)
    else:
        db_session.add(DuplicateRemoval(
            project_id=project_id,
            normalized_text=req.normalized_text,
            kept_normalized_text=kept_norm,
            removed_req_id=remove_req_id,
            kept_req_id=kept_req_id,
            removed_at=datetime.now(timezone.utc),
        ))

    active_reqs = db_session.scalars(
        select(Requirement).where(
            Requirement.analysis_id == analysis_id,
            Requirement.is_active == True,  # noqa: E712
        )
    ).all()
    analysis = db_session.get(Analysis, analysis_id)
    if analysis:
        analysis.batch_score = (
            round(sum(r.total_score for r in active_reqs) / len(active_reqs), 1)
            if active_reqs
            else 0.0
        )
    db_session.commit()
    return True


def restore_duplicate_requirement(
    db_session,
    project_id: int,
    analysis_id: int,
    req_id: str,
) -> bool:
    """Restore a previously removed duplicate requirement and remove its persisted suppression."""
    req = db_session.scalars(
        select(Requirement).where(
            Requirement.analysis_id == analysis_id,
            Requirement.req_id == req_id,
        )
    ).first()
    if not req:
        return False
    req.is_active = True

    existing = db_session.scalars(
        select(DuplicateRemoval).where(
            DuplicateRemoval.project_id == project_id,
            DuplicateRemoval.normalized_text == req.normalized_text,
        )
    ).first()
    if existing:
        db_session.delete(existing)

    active_reqs = db_session.scalars(
        select(Requirement).where(
            Requirement.analysis_id == analysis_id,
            Requirement.is_active == True,  # noqa: E712
        )
    ).all()
    analysis = db_session.get(Analysis, analysis_id)
    if analysis:
        analysis.batch_score = (
            round(sum(r.total_score for r in active_reqs) / len(active_reqs), 1)
            if active_reqs
            else 0.0
        )
    db_session.commit()
    return True


