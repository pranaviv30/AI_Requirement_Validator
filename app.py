"""Flask web application for ReqVerify: AI-Based Requirements Analysis & Validation."""

from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import secrets
import sys
import threading
from functools import wraps
from time import perf_counter

from dotenv import load_dotenv
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from analysis_service import (
    add_semantic_duplicates,
    analyze_requirements,
)
from auth_service import (
    authenticate_user,
    ensure_default_user,
    register_user,
)
from config import (
    DEVELOPMENT_PASSWORD,
    DEVELOPMENT_USERNAME,
    DUPLICATE_SIMILARITY_DEFAULT,
    MAX_REQUIREMENTS,
    OCR_ENABLED,
    SEMANTIC_THRESHOLD,
)
from database import (
    Analysis,
    ConflictPair,
    DuplicatePair,
    Project,
    Requirement,
    Rewrite,
    SessionLocal,
    TraceLink,
    get_or_create_default_project,
    init_db,
    load_analysis_from_db,
    remove_duplicate_requirement,
    restore_duplicate_requirement,
    save_analysis_to_db,
)
from document_reader import read_requirements, read_requirements_with_metadata
from improvement_generator import generate_suggestions
from job_service import (
    get_active_job_for_project,
    get_job_status,
    is_nli_pending,
    submit_analysis_job,
    submit_duplicate_search_job,
)
from nlp_loader import get_models_status, warmup_models
from quality_scorer import plain_issue_text, score_breakdown
from report_generator import build_report_context, report_docx
from requirement_validator import validate_requirement_detailed
from traceability_service import (
    compute_traceability_metrics,
    create_trace_link,
    get_project_trace_links,
    sync_automatic_trace_links,
    update_trace_link_status,
)

LOGGER = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

load_dotenv()

app = Flask(__name__)
_https_enabled = os.environ.get("FLASK_HTTPS") == "1"
app.secret_key = os.environ.get("REQUIREMENTS_APP_SECRET")

if not app.secret_key:
    if _https_enabled:
        raise RuntimeError(
            "REQUIREMENTS_APP_SECRET environment variable must be set when FLASK_HTTPS=1."
        )
    app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
    LOGGER.warning(
        "REQUIREMENTS_APP_SECRET is not set; generated a random development secret key."
    )

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=_https_enabled,
)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

_APP_SESSION_MARKER = secrets.token_urlsafe(16)


# Database and model initialization on launch
with app.app_context():
    try:
        init_db()
        ensure_default_user()
    except Exception as exc:
        LOGGER.warning("DB initialization warning: %s", exc)

if (
    "unittest" not in sys.modules
    and os.environ.get("REQVERIFY_SKIP_WARMUP") != "1"
    and (os.environ.get("FLASK_DEBUG") != "1" or os.environ.get("WERKZEUG_RUN_MAIN") == "true")
):
    threading.Thread(target=warmup_models, daemon=True, name="reqverify_warmup").start()


@app.teardown_appcontext
def shutdown_db_session(exception=None):
    """Remove SQLAlchemy scoped session after each request."""
    SessionLocal.remove()


@app.context_processor
def inject_models_status():
    """Expose model loading state to base.html topbar indicator on every page."""
    return {"models_status": get_models_status()}


@app.template_filter("plain_issue")
def plain_issue_filter(issue):
    return plain_issue_text(issue) if isinstance(issue, dict) else str(issue)


_SERVER_STARTED_AT = datetime.now(timezone.utc).isoformat()


def compute_code_hash() -> tuple[str, int]:
    """Compute SHA-256 hash of templates/, static/, and root .py files."""
    root = Path(__file__).resolve().parent
    files = sorted(
        list(root.glob("*.py"))
        + [p for p in (root / "templates").rglob("*") if p.is_file()]
        + [p for p in (root / "static").rglob("*") if p.is_file()],
        key=lambda p: p.relative_to(root).as_posix(),
    )
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest(), len(files)


@app.route("/version", methods=["GET"])
def version():
    """Return SHA-256 hash of project source/template/static files and server start time."""
    code_hash, count = compute_code_hash()
    return jsonify({
        "hash": code_hash,
        "started_at": _SERVER_STARTED_AT,
        "files_hashed": count,
    })


@app.route("/health", methods=["GET"])
def health():
    """Return startup readiness and individual model statuses."""
    st = get_models_status()
    return jsonify({
        "status": "ready" if st.get("core_ready") else "loading",
        **st,
    })


def csrf_token():
    return secrets.token_urlsafe(32)


def valid_csrf_token(expected, supplied):
    import hmac
    return bool(
        expected
        and supplied
        and hmac.compare_digest(expected, supplied)
    )


def _authenticated():
    return (
        "user" in session
        and session.get("app_session_marker") == _APP_SESSION_MARKER
    )


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not _authenticated():
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.template_filter("highlight_evidence")
def highlight_evidence_filter(text, issues):
    """Safely highlight unclear/vague evidence terms inside requirement text."""
    import re as _re
    from markupsafe import Markup, escape
    raw = str(text or "")
    _ORDINARY_WORDS = {
        "allow", "allows", "allowed", "enable", "enables", "enabled",
        "permit", "permits", "permitted", "prevent", "prevents", "prevented",
        "require", "requires", "required", "shall", "must", "should", "may",
        "can", "will", "could", "would", "system", "user", "users",
        "no recognised actor", "no verb detected", "no condition or limit", "empty text",
    }
    _HIGHLIGHT_TYPES = {"Ambiguity", "Placeholder Term", "Vague Non-Functional Requirement"}
    terms = sorted(
        {
            str(iss.get("evidence", "")).strip(" '\"")
            for iss in (issues or [])
            if iss.get("evidence")
            and str(iss.get("issue_type", "")).strip() in _HIGHLIGHT_TYPES
            and len(str(iss.get("evidence", "")).strip(" '\"")) >= 2
            and str(iss.get("evidence", "")).strip(" '\"").casefold() not in _ORDINARY_WORDS
        },
        key=len,
        reverse=True,
    )
    if not terms:
        return escape(raw)
    escaped = str(escape(raw))
    for term in terms:
        pat = _re.compile(rf"\b({_re.escape(str(escape(term)))})\b", _re.IGNORECASE)
        escaped = pat.sub(r'<strong class="hl-term">\1</strong>', escaped, count=1)
    return Markup(escaped)


@app.context_processor
def inject_csrf():
    if "csrf_token" not in session:
        session["csrf_token"] = csrf_token()
    return {"csrf_token": session["csrf_token"]}


def get_current_analysis():
    """Retrieve active analysis data from in-memory session or database."""
    if "analysis" in session and session["analysis"]:
        data = session["analysis"]
        if isinstance(data, list):
            return {
                "requirements": data,
                "score": session.get("score", {}),
                "exact_duplicates": session.get("exact_duplicates", []),
                "semantic_duplicates": session.get("semantic_duplicates", []),
                "conflicts": session.get("conflicts", []),
            }
        return data

    analysis_id = session.get("analysis_id")
    user_id = session.get("user_id")
    if analysis_id:
        db = SessionLocal()
        try:
            db_data = load_analysis_from_db(db, analysis_id, user_id)
            if db_data:
                return db_data
        except Exception as exc:
            LOGGER.warning("Failed to load analysis %s from DB: %s", analysis_id, exc)
        finally:
            db.close()
    return None


def _requirements_from_form():
    upload = request.files.get("document")
    if upload and upload.filename:
        return read_requirements_with_metadata(
            upload.filename,
            upload.read(),
        )

    raw_text = request.form.get("requirements", "")
    return [
        {
            "text": line.strip(),
            "source_file": None,
            "source_section": None,
            "source_line": idx,
        }
        for idx, line in enumerate(raw_text.splitlines(), start=1)
        if line.strip()
    ]


@app.route("/", methods=["GET"])
def home():
    if not _authenticated():
        return redirect(url_for("login"))
    return redirect(url_for("dashboard"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        if "user" in session and not _authenticated():
            session.clear()

    if request.method == "POST":
        if not valid_csrf_token(
            session.get("csrf_token"),
            request.form.get("csrf_token"),
        ):
            flash("Invalid form submission. Please try again.", "error")
            return render_template("login.html", title="Sign in")

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user, err = authenticate_user(username, password)
        if user:
            session.clear()
            uname = user["username"] if isinstance(user, dict) else user.username
            uid = user["id"] if isinstance(user, dict) else user.id
            session["user"] = uname
            session["user_id"] = uid
            session["csrf_token"] = csrf_token()
            session["app_session_marker"] = _APP_SESSION_MARKER
            return redirect(url_for("dashboard"))

        flash(err or "Invalid username or password", "error")

    return render_template("login.html", title="Sign in")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        if not valid_csrf_token(
            session.get("csrf_token"),
            request.form.get("csrf_token"),
        ):
            flash("Invalid form submission. Please try again.", "error")
            return render_template("register.html", title="Register")

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if password != confirm:
            flash("Passwords do not match.", "error")
            return render_template("register.html", title="Register")

        user, err = register_user(username, password)
        if user:
            flash("Account registered successfully! You may now sign in.", "success")
            return redirect(url_for("login"))

        flash(err, "error")

    return render_template("register.html", title="Register")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    analysis = get_current_analysis()
    return render_template(
        "dashboard.html",
        title="Dashboard",
        analysis=analysis,
    )


@app.route("/analyze", methods=["GET", "POST"])
@login_required
def analyze():
    user_id = session.get("user_id")
    active_job = None
    if user_id:
        db = SessionLocal()
        try:
            project = get_or_create_default_project(db, user_id)
            active_job = get_active_job_for_project(project.id)
        finally:
            db.close()

    if request.method == "POST":
        run_async = request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.form.get("async") == "1"
        try:
            requirements = _requirements_from_form()
            if not requirements:
                raise ValueError("Enter at least one requirement or upload a document.")

            if len(requirements) > MAX_REQUIREMENTS:
                raise ValueError(f"Use no more than {MAX_REQUIREMENTS} requirements.")

            if run_async and user_id:
                db = SessionLocal()
                try:
                    project = get_or_create_default_project(db, user_id)
                    if get_active_job_for_project(project.id):
                        return jsonify({
                            "status": "error",
                            "error": "An analysis job is already running for this project. Please wait for it to finish.",
                        }), 409
                    job_id = submit_analysis_job(user_id, project.id, requirements)
                    session["project_id"] = project.id
                    session.pop("analysis", None)
                    session.pop("requirements", None)
                    session.pop("rewrite_suggestions", None)
                    return jsonify({"status": "queued", "job_id": job_id})
                finally:
                    db.close()

            # Synchronous fallback (e.g. non-JS / test client)
            analysis_data = analyze_requirements(requirements)

            if user_id:
                db = SessionLocal()
                try:
                    project = get_or_create_default_project(db, user_id)
                    if get_active_job_for_project(project.id):
                        raise ValueError("An analysis job is already running for this project. Please wait for it to finish.")
                    db_analysis = save_analysis_to_db(db, user_id, project.id, analysis_data)
                    sync_automatic_trace_links(db, project.id, analysis_data)
                    db.commit()
                    session["analysis_id"] = db_analysis.id
                    session["project_id"] = project.id
                    session.pop("analysis", None)
                    session.pop("requirements", None)
                finally:
                    db.close()
            else:
                session["analysis"] = analysis_data

            session.pop("rewrite_suggestions", None)
            flash(f"Analyzed {len(requirements)} requirements.", "success")
            return redirect(url_for("results"))

        except (RuntimeError, ValueError) as exc:
            if run_async:
                return jsonify({"status": "error", "error": str(exc)}), 400
            flash(str(exc), "error")

    return render_template(
        "analyze.html",
        title="Analyze Requirements",
        active_job_id=active_job.id if active_job else None,
        models_status=get_models_status(),
        ocr_enabled=OCR_ENABLED,
        prefill_text="",
    )


@app.route("/analyze/extract-scan", methods=["POST"])
@login_required
def analyze_extract_scan():
    if not OCR_ENABLED:
        flash("Text reading is not set up on this computer. Paste the text or upload a Word or text file.", "error")
        return redirect(url_for("analyze"))

    from document_reader import extract_text_from_scan

    upload = request.files.get("document")
    if not upload or not upload.filename:
        flash("Choose an image (.png, .jpg, .jpeg) or scanned PDF first.", "error")
        return redirect(url_for("analyze"))

    try:
        extracted = extract_text_from_scan(upload.filename, upload.read())
        if not extracted.strip():
            flash(f"Could not read '{upload.filename}'. No readable text was found.", "error")
        else:
            flash(f"Text extracted from '{upload.filename}'. Review and edit below before analyzing.", "success")
    except (RuntimeError, ValueError) as exc:
        extracted = ""
        flash(str(exc), "error")

    return render_template(
        "analyze.html",
        title="Analyze Requirements",
        active_job_id=None,
        models_status=get_models_status(),
        ocr_enabled=OCR_ENABLED,
        prefill_text=extracted,
    )


@app.route("/api/v1/models-status", methods=["GET"])
@login_required
def models_status_api():
    """Return startup model loading state for the Analyze page banner."""
    return jsonify(get_models_status())


@app.route("/api/v1/jobs/<job_id>", methods=["GET"])
@login_required
def job_status_api(job_id):
    """Poll job status for background analysis."""
    user_id = session.get("user_id")
    status_info = get_job_status(job_id, user_id)
    if not status_info:
        return jsonify({"error": "Job not found"}), 404
    
    # If completed and session doesn't have active analysis_id, set it
    if status_info["status"] == "completed" and status_info["result_id"]:
        session["analysis_id"] = status_info["result_id"]
    return jsonify(status_info)


def _render_review_page():
    from quality_scorer import plain_classification, plain_issue_meta

    analysis = get_current_analysis()
    if not analysis:
        return redirect(url_for("analyze"))

    from quality_scorer import match_requirement_search

    status_filter = request.args.get("status", "all").strip().lower()
    if status_filter == "needs_rewriting":
        status_filter = "critical"
    elif status_filter == "needs_minor_fixes":
        status_filter = "minor"
    search_q = request.args.get("q", "").strip()
    try:
        page = max(1, int(request.args.get("page", 1)))
    except ValueError:
        page = 1
    per_page = 10

    selected = []
    cached_rewrites = session.get("rewrite_suggestions", {})
    counts = {"all": 0, "critical": 0, "minor": 0, "clear_count": 0}

    for record in analysis.get("requirements", []):
        req_id = record.get("id")
        if cached_rewrites.get(req_id):
            alternatives = cached_rewrites[req_id]
            generation_error = None
        else:
            try:
                alternatives = generate_suggestions(
                    record["text"],
                    record.get("issues", []),
                )
                generation_error = None
                if alternatives:
                    cached_rewrites[req_id] = alternatives
                else:
                    cached_rewrites.pop(req_id, None)
                    if record.get("issues"):
                        generation_error = (
                            "No suggestion could be prepared for the detected "
                            "issues. Reload this page to retry."
                        )
            except RuntimeError as exc:
                LOGGER.exception("Rewrite suggestion failed for %s", req_id)
                alternatives = []
                cached_rewrites.pop(req_id, None)
                generation_error = str(exc)

        issues = record.get("issues", [])
        raw_status = str(record.get("status") or "")
        if not issues:
            plain_status = "Compliant / Clear"
            status_key = "clear_count"
        elif raw_status in {
            "Critical / Major Revisions",
            "Needs rewrite",
            "Needs decision",
            "Needs rewriting",
        }:
            plain_status = "Critical / Major Revisions"
            status_key = "critical"
        else:
            plain_status = "Minor Improvements"
            status_key = "minor"

        counts["all"] += 1
        counts[status_key] += 1

        filter_target = "clear_count" if status_filter == "clear" else status_filter
        if filter_target in {"critical", "minor", "clear_count"} and status_key != filter_target:
            continue
        if search_q and not match_requirement_search(str(req_id or ""), str(record.get("text", "")), search_q):
            continue

        selected.append({
            **record,
            "plain_status": plain_status,
            "plain_classification": plain_classification(record.get("category", "")),
            "plain_issues": [plain_issue_meta(i) for i in issues],
            "alternatives": alternatives,
            "generation_error": generation_error,
        })

    session["rewrite_suggestions"] = cached_rewrites
    total_filtered = len(selected)
    total_pages = max(1, (total_filtered + per_page - 1) // per_page)
    page = min(page, total_pages)
    start_idx = (page - 1) * per_page
    paged_records = selected[start_idx:start_idx + per_page]

    return render_template(
        "review.html",
        title="Review",
        analysis=analysis,
        records=paged_records,
        total_requirements=counts["all"],
        total_filtered=total_filtered,
        counts=counts,
        status_filter=status_filter,
        search_q=search_q,
        page=page,
        total_pages=total_pages,
    )


@app.route("/review")
@login_required
def review():
    return _render_review_page()


# Alias endpoints for backwards compatibility with existing templates/tests
app.add_url_rule("/results", endpoint="results", view_func=login_required(_render_review_page))
app.add_url_rule("/rewrites", endpoint="rewrites", view_func=login_required(_render_review_page))


@app.route("/duplicates", methods=["GET", "POST"])
@login_required
def duplicates():
    analysis = get_current_analysis()
    requirements = session.get("requirements", [])
    if not requirements and analysis:
        requirements = [req["text"] for req in analysis.get("requirements", [])]

    analysis = analysis or {
        "requirements": [],
        "exact_duplicates": [],
        "semantic_duplicates": None,
        "duplicate_groups": {"same_requirement": [], "same_meaning": [], "related_manual": []},
        "semantic_threshold": None,
    }
    dup_job_stage = None

    if request.method == "POST":
        try:
            if not requirements:
                raise ValueError("Analyze requirements first, then run duplicate review.")

            raw_thresh = (request.form.get("threshold") or "").strip()
            threshold = float(raw_thresh) if raw_thresh else DUPLICATE_SIMILARITY_DEFAULT
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("Similarity threshold must be between 0 and 1.")

            analysis_id = session.get("analysis_id")
            project_id = session.get("project_id") or 1
            if not get_models_status().get("core_ready") and analysis_id:
                job_id = submit_duplicate_search_job(project_id, analysis_id, threshold)
                dup_job_stage = get_job_status(job_id).get("stage", "Queued...")
                flash("Semantic search queued and will run automatically once models finish loading.", "info")
                return render_template(
                    "duplicates.html",
                    title="Duplicate Review",
                    analysis=analysis,
                    config_default_threshold=DUPLICATE_SIMILARITY_DEFAULT,
                    dup_job_stage=dup_job_stage,
                )

            analysis["semantic_duplicates"] = None
            analysis["semantic_threshold"] = threshold
            add_semantic_duplicates(analysis, requirements, threshold)

            if analysis_id:
                db = SessionLocal()
                try:
                    db_analysis = db.get(Analysis, analysis_id)
                    if db_analysis:
                        db.query(DuplicatePair).filter_by(
                            analysis_id=analysis_id,
                            duplicate_type="semantic",
                        ).delete()
                        for sdup in (analysis.get("semantic_duplicates") or []):
                            db.add(DuplicatePair(
                                analysis_id=analysis_id,
                                first_req_id=sdup.get("first_req_id", sdup.get("req1", "")),
                                second_req_id=sdup.get("second_req_id", sdup.get("req2", "")),
                                first_text=sdup.get("first_text", sdup.get("text1", "")),
                                second_text=sdup.get("second_text", sdup.get("text2", "")),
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
                        project_id = session.get("project_id") or db_analysis.project_id
                        sync_automatic_trace_links(db, project_id, analysis)
                        db.commit()
                except Exception as exc:
                    db.rollback()
                    LOGGER.warning("Could not persist semantic duplicates: %s", exc)
                finally:
                    db.close()
            else:
                session["analysis"] = analysis

            flash("Duplicate review updated.", "success")

        except (RuntimeError, ValueError) as exc:
            flash(str(exc), "error")

    n_reqs = len(analysis.get("requirements") or [])
    pair_count = (n_reqs * (n_reqs - 1)) // 2
    return render_template(
        "duplicates.html",
        title="Duplicate Review",
        analysis=analysis,
        config_default_threshold=DUPLICATE_SIMILARITY_DEFAULT,
        dup_job_stage=dup_job_stage,
        pair_count=pair_count,
    )


@app.route("/duplicates/remove", methods=["POST"])
@login_required
def remove_duplicate():
    remove_req_id = (request.form.get("remove_req_id") or "").strip()
    kept_req_id = (request.form.get("kept_req_id") or "").strip()
    analysis_id = session.get("analysis_id")
    project_id = session.get("project_id") or 1
    if analysis_id and remove_req_id and kept_req_id:
        db = SessionLocal()
        try:
            if remove_duplicate_requirement(db, project_id, analysis_id, remove_req_id, kept_req_id):
                flash(f"Removed {remove_req_id} (kept {kept_req_id}).", "success")
            else:
                flash("Could not find requirement to remove.", "error")
        finally:
            db.close()
    return redirect(url_for("duplicates"))


@app.route("/duplicates/restore", methods=["POST"])
@login_required
def restore_duplicate():
    req_id = (request.form.get("req_id") or "").strip()
    analysis_id = session.get("analysis_id")
    project_id = session.get("project_id") or 1
    if analysis_id and req_id:
        db = SessionLocal()
        try:
            if restore_duplicate_requirement(db, project_id, analysis_id, req_id):
                flash(f"Restored {req_id} to the active set.", "success")
            else:
                flash("Could not find requirement to restore.", "error")
        finally:
            db.close()
    return redirect(url_for("duplicates"))


@app.route("/conflicts")
@login_required
def conflicts():
    analysis = get_current_analysis()
    if not analysis:
        return redirect(url_for("analyze"))

    n_reqs = len(analysis.get("requirements") or [])
    pair_count = (n_reqs * (n_reqs - 1)) // 2
    conflict_rules = [
        "exact-trigger numbers",
        "zero-target limits",
        "modal polarity",
        "allow vs prevent",
        "authentication",
        "feature state",
        "access mode",
    ]
    return render_template(
        "conflicts.html",
        title="Conflict Review",
        analysis=analysis,
        nli_pending=is_nli_pending(session.get("analysis_id")),
        pair_count=pair_count,
        conflict_rules=conflict_rules,
        conflict_threshold=0.70,
    )


@app.route("/relationships")
@app.route("/traceability")
@login_required
def traceability():
    user_id = session.get("user_id")
    link_type_filter = request.args.get("link_type", "all")
    search_query = request.args.get("q", "").strip()
    try:
        links_page = max(1, int(request.args.get("links_page", 1)))
    except (TypeError, ValueError):
        links_page = 1
    try:
        matrix_page = max(1, int(request.args.get("matrix_page", 1)))
    except (TypeError, ValueError):
        matrix_page = 1
    status_filter = request.args.get("status", "all")
    impact_req = request.args.get("impact_req", "").strip()
    db = SessionLocal()
    try:
        project = get_or_create_default_project(db, user_id or 1)
        project_id = project.id
        session["project_id"] = project_id
        metrics = compute_traceability_metrics(
            project_id,
            link_type_filter=link_type_filter,
            status_filter=status_filter,
            search_query=search_query,
            links_page=links_page,
            matrix_page=matrix_page,
            impact_req=impact_req,
        )
        return render_template(
            "traceability.html",
            title="Traceability",
            metrics=metrics,
            link_type_filter=link_type_filter,
            status_filter=status_filter,
            search_query=search_query,
        )
    finally:
        db.close()


@app.route("/reports")
@login_required
def reports():
    analysis = get_current_analysis()
    if not analysis:
        return redirect(url_for("analyze"))

    return render_template(
        "reports.html",
        title="Reports and Exports",
        analysis=analysis,
    )


@app.route("/reports/preview")
@login_required
def report_preview():
    analysis = get_current_analysis()
    if not analysis:
        return redirect(url_for("analyze"))

    project_id = session.get("project_id", 1)
    metrics = compute_traceability_metrics(project_id)
    project_name = "ReqVerify Project"
    db = SessionLocal()
    try:
        proj = db.get(Project, project_id)
        if proj and proj.name:
            project_name = proj.name
    finally:
        db.close()

    rewrite_suggestions = session.get("rewrite_suggestions")
    if not isinstance(rewrite_suggestions, dict):
        rewrite_suggestions = {}
    report_ctx = build_report_context(
        analysis,
        project_name=project_name,
        traceability_metrics=metrics,
        rewrite_suggestions=rewrite_suggestions,
    )

    return render_template(
        "report_preview.html",
        title="Quality Report Preview",
        report=report_ctx,
    )


@app.route("/reports/docx")
@login_required
def download_word_report():
    analysis = get_current_analysis()
    requirements = session.get("requirements", [])
    if not requirements and analysis:
        requirements = [r["text"] for r in analysis.get("requirements", [])]
    if not requirements:
        return redirect(url_for("analyze"))

    project_id = session.get("project_id", 1)
    trace_links = get_project_trace_links(project_id)
    metrics = compute_traceability_metrics(project_id)
    project_name = "ReqVerify Project"
    db = SessionLocal()
    try:
        proj = db.get(Project, project_id)
        if proj and proj.name:
            project_name = proj.name
    finally:
        db.close()

    rewrite_suggestions = session.get("rewrite_suggestions")
    if not isinstance(rewrite_suggestions, dict):
        rewrite_suggestions = {}
    try:
        data = report_docx(
            requirements,
            analysis.get("semantic_duplicates", []) if analysis else [],
            rewrite_suggestions,
            analysis_data=analysis,
            trace_links=trace_links,
            project_name=project_name,
            matrix_rows=metrics.get("matrix_rows", []),
            traceability_metrics=metrics,
        )
    except Exception:
        LOGGER.exception("Word report generation failed")
        raise
    session["rewrite_suggestions"] = rewrite_suggestions

    return send_file(
        io.BytesIO(data),
        as_attachment=True,
        download_name="requirements-report.docx",
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


@app.route("/evaluation")
@login_required
def evaluation():
    if not app.config.get("EXPOSE_EVALUATION") and not os.environ.get("EXPOSE_EVALUATION"):
        return render_template("base.html", title="Not Found"), 404

    results_path = os.path.join("data", "evaluation_results.json")
    results = None
    if os.path.exists(results_path):
        try:
            with open(results_path, encoding="utf-8") as f:
                results = json.load(f)
        except Exception as exc:
            LOGGER.warning("Could not load evaluation_results.json: %s", exc)

    return render_template(
        "evaluation.html",
        title="Model Evaluation & Accuracy",
        evaluation=results,
    )


def free_port(port: int = 5000, wait_seconds: float = 2.0) -> None:
    """Terminate any existing process listening on `port` (excluding current PID) and wait until free."""
    import signal
    import socket
    import subprocess
    import time

    my_pid = os.getpid()
    pids: set[int] = set()
    try:
        if os.name == "nt":
            out = subprocess.check_output(["netstat", "-ano", "-p", "TCP"], text=True, stderr=subprocess.DEVNULL)
            suffix = f":{port}"
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(suffix):
                    try:
                        pid = int(parts[4])
                        if pid > 0 and pid != my_pid:
                            pids.add(pid)
                    except ValueError:
                        pass
        else:
            out = subprocess.check_output(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], text=True, stderr=subprocess.DEVNULL)
            for tok in out.split():
                try:
                    pid = int(tok)
                    if pid > 0 and pid != my_pid:
                        pids.add(pid)
                except ValueError:
                    pass
    except Exception:
        pass

    for pid in pids:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False)
            else:
                os.kill(pid, signal.SIGTERM)
        except Exception:
            pass

    if pids:
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.2)
                if sock.connect_ex(("127.0.0.1", port)) != 0:
                    break
            time.sleep(0.1)


if __name__ == "__main__":
    port = int(os.environ.get("REQVERIFY_PORT", "5000"))
    if os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        free_port(port)
    app.run(
        host=os.environ.get("REQVERIFY_HOST", "127.0.0.1"),
        port=port,
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
