"""Flask web application for ReqVerify: AI-Based Requirements Analysis & Validation."""

import io
import json
import logging
import math
import os
import secrets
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
    MAX_REQUIREMENTS,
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
    TestCase,
    TraceLink,
    get_or_create_default_project,
    init_db,
    load_analysis_from_db,
    save_analysis_to_db,
)
from document_reader import read_requirements
from improvement_generator import generate_suggestions
from job_service import get_job_status, submit_analysis_job
from nlp_loader import warmup_models
from quality_scorer import score_breakdown
from report_generator import report_docx, report_xlsx, report_csv, report_json
from requirement_validator import validate_requirement_detailed
from testcase_generator import (
    generate_and_save_test_cases,
    generate_test_case_for_requirement,
    get_project_test_cases,
    export_test_cases_csv,
)
from traceability_service import (
    create_trace_link,
    delete_trace_link,
    get_project_trace_links,
    compute_traceability_metrics,
    export_traceability_csv,
)

LOGGER = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("REQUIREMENTS_APP_SECRET")

if not app.secret_key:
    # Fallback to persistent local key or generate development secret
    app.secret_key = os.environ.get("FLASK_SECRET_KEY", "reqverify-dev-secret-key-3918471298471204")

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("FLASK_HTTPS") == "1",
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


@app.teardown_appcontext
def shutdown_db_session(exception=None):
    """Remove SQLAlchemy scoped session after each request."""
    SessionLocal.remove()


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
        return read_requirements(
            upload.filename,
            upload.read(),
        )

    raw_text = request.form.get("requirements", "")
    return [
        line.strip()
        for line in raw_text.splitlines()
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
    if request.method == "POST":
        try:
            requirements = _requirements_from_form()
            if not requirements:
                raise ValueError("Enter at least one requirement or upload a document.")

            if len(requirements) > MAX_REQUIREMENTS:
                raise ValueError(f"Use no more than {MAX_REQUIREMENTS} requirements.")

            user_id = session.get("user_id")
            
            # Check for async job request
            run_async = request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.form.get("async") == "1"
            if run_async and user_id:
                db = SessionLocal()
                try:
                    project = get_or_create_default_project(db, user_id)
                    job_id = submit_analysis_job(user_id, project.id, requirements)
                    return jsonify({"status": "queued", "job_id": job_id})
                finally:
                    db.close()

            # Synchronous execution
            analysis_data = analyze_requirements(requirements)
            
            # Persist to database if authenticated with user_id
            if user_id:
                db = SessionLocal()
                try:
                    project = get_or_create_default_project(db, user_id)
                    db_analysis = save_analysis_to_db(db, user_id, project.id, analysis_data)
                    session["analysis_id"] = db_analysis.id
                    session["project_id"] = project.id
                finally:
                    db.close()

            session["requirements"] = requirements
            session["analysis"] = analysis_data
            session.pop("rewrite_suggestions", None)

            flash(f"Analyzed {len(requirements)} requirements.", "success")
            return redirect(url_for("results"))

        except (RuntimeError, ValueError) as exc:
            flash(str(exc), "error")

    return render_template(
        "analyze.html",
        title="Analyze Requirements",
    )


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


@app.route("/results")
@login_required
def results():
    analysis = get_current_analysis()
    if not analysis:
        return redirect(url_for("analyze"))

    return render_template(
        "results.html",
        title="Classification and Issues",
        analysis=analysis,
    )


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
        "semantic_threshold": None,
    }

    if request.method == "POST":
        try:
            if not requirements:
                raise ValueError("Analyze requirements first, then run duplicate review.")

            threshold = float(request.form.get("threshold", SEMANTIC_THRESHOLD))
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("Similarity threshold must be between 0 and 1.")

            analysis["semantic_duplicates"] = None
            analysis["semantic_threshold"] = threshold
            session["analysis"] = analysis

            add_semantic_duplicates(analysis, requirements, threshold)
            session["analysis"] = analysis

            # Update DB record if present
            analysis_id = session.get("analysis_id")
            if analysis_id and analysis.get("semantic_duplicates"):
                db = SessionLocal()
                try:
                    for sdup in analysis["semantic_duplicates"]:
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
                    db.commit()
                except Exception as exc:
                    LOGGER.warning("Could not persist semantic duplicates: %s", exc)
                finally:
                    db.close()

            flash("Semantic review completed. Findings require human confirmation.", "success")

        except (RuntimeError, ValueError) as exc:
            flash(str(exc), "error")

    return render_template(
        "duplicates.html",
        title="Semantic Duplicates",
        analysis=analysis,
    )


@app.route("/conflicts")
@login_required
def conflicts():
    analysis = get_current_analysis()
    if not analysis:
        return redirect(url_for("analyze"))

    return render_template(
        "conflicts.html",
        title="Conflict Review",
        analysis=analysis,
    )


@app.route("/rewrites")
@login_required
def rewrites():
    analysis = get_current_analysis()
    if not analysis:
        return redirect(url_for("analyze"))

    selected = []
    route_started = perf_counter()
    cached_rewrites = session.get("rewrite_suggestions", {})

    for record in analysis.get("requirements", []):
        generation_started = perf_counter()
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

        selected.append({
            **record,
            "alternatives": alternatives,
            "generation_error": generation_error,
        })

    session["rewrite_suggestions"] = cached_rewrites
    return render_template(
        "rewrites.html",
        title="Rewrite Suggestions",
        records=selected,
    )


@app.route("/rewrites/accept", methods=["POST"])
@login_required
def accept_rewrite():
    if not valid_csrf_token(
        session.get("csrf_token"),
        request.form.get("csrf_token") or request.headers.get("X-CSRFToken"),
    ):
        if request.is_json:
            return jsonify({"status": "error", "message": "Invalid CSRF token"}), 400
        flash("Invalid security token. Please try again.", "error")
        return redirect(url_for("rewrites"))

    req_id = request.form.get("req_id") or (request.json.get("req_id") if request.is_json else None)
    revised_text = request.form.get("revised_text") or (request.json.get("revised_text") if request.is_json else None)

    if not req_id or not revised_text or not str(revised_text).strip():
        if request.is_json:
            return jsonify({"status": "error", "message": "Requirement ID and revised text are required"}), 400
        flash("Requirement ID and revised text are required.", "error")
        return redirect(url_for("rewrites"))

    revised_text = str(revised_text).strip()
    analysis_id = session.get("analysis_id")
    user_id = session.get("user_id")

    db = SessionLocal()
    try:
        db_analysis = None
        db_req = None
        if analysis_id:
            db_analysis = db.get(Analysis, analysis_id)
            if db_analysis:
                db_req = db.query(Requirement).filter_by(analysis_id=db_analysis.id, req_id=req_id).first()

        old_score = 100.0
        new_score = 100.0
        new_batch_score = 100.0
        if db_req:
            old_score = db_req.total_score
            rev_count = db.query(Rewrite).filter_by(requirement_id=db_req.id).count()
            rewrite = Rewrite(
                requirement_id=db_req.id,
                original_text=db_req.text,
                suggested_text=revised_text,
                user_status="accepted",
                revision_number=rev_count + 1,
            )
            db.add(rewrite)
            db_req.text = revised_text
            db_req.normalized_text = revised_text.lower().strip()

            new_issues = validate_requirement_detailed(revised_text)
            from database import Issue
            db.query(Issue).filter_by(requirement_id=db_req.id).delete()
            for iss in new_issues:
                db_iss = Issue(
                    requirement_id=db_req.id,
                    rule_id=iss.get("rule_id", "AMB-01"),
                    issue_type=iss.get("issue_type", "Ambiguity"),
                    severity=iss.get("severity", "medium"),
                    evidence=iss.get("evidence", ""),
                    explanation=iss.get("explanation", ""),
                    suggestion=iss.get("suggestion", ""),
                    penalty=float(iss.get("penalty", 0.0)),
                    detection_method=iss.get("detection_method", "rule"),
                )
                db.add(db_iss)

            all_reqs = db.query(Requirement).filter_by(analysis_id=db_analysis.id).order_by(Requirement.id).all()
            all_texts = [r.text for r in all_reqs]
            score_res = score_breakdown(all_texts)
            db_analysis.batch_score = score_res["final_score"]
            db_analysis.grade = score_res["grade"]
            for idx, r_score in enumerate(score_res.get("requirement_scores", [])):
                if idx < len(all_reqs):
                    all_reqs[idx].total_score = r_score["score"]
                    all_reqs[idx].grade = r_score["grade"]
                    for dim, val in r_score.get("dimension_scores", {}).items():
                        if hasattr(all_reqs[idx], f"{dim}_score"):
                            setattr(all_reqs[idx], f"{dim}_score", val)
            db.commit()
            new_score = db_req.total_score
            new_batch_score = db_analysis.batch_score
            session["analysis"] = load_analysis_from_db(db, db_analysis.id, user_id)
        else:
            cur_analysis = session.get("analysis", {})
            reqs = cur_analysis.get("requirements", [])
            for r in reqs:
                if r.get("id") == req_id:
                    r["text"] = revised_text
                    r["issues"] = validate_requirement_detailed(revised_text)
                    break
            all_texts = [r["text"] for r in reqs]
            new_score_data = score_breakdown(all_texts)
            cur_analysis["score"] = new_score_data
            cur_analysis["batch_score"] = new_score_data["batch_score"]
            cur_analysis["grade"] = new_score_data["grade"]
            session["analysis"] = cur_analysis
            new_score = new_score_data["final_score"]
            new_batch_score = new_score_data["batch_score"]

        delta_score = round(new_score - old_score, 1)
        cached_rewrites = session.get("rewrite_suggestions", {})
        cached_rewrites.pop(req_id, None)
        session["rewrite_suggestions"] = cached_rewrites

        if request.is_json:
            return jsonify({
                "status": "success",
                "req_id": req_id,
                "old_score": old_score,
                "new_score": new_score,
                "delta_score": delta_score,
                "batch_score": new_batch_score,
                "revised_text": revised_text,
            })

        flash(
            f"Requirement {req_id} updated. Quality score changed by {delta_score:+0.1f} points (now {new_score:0.1f}/100).",
            "success",
        )
        return redirect(url_for("rewrites"))
    except Exception as exc:
        db.rollback()
        LOGGER.exception("Failed to accept rewrite for %s: %s", req_id, exc)
        if request.is_json:
            return jsonify({"status": "error", "message": str(exc)}), 500
        flash(f"Failed to update requirement: {exc}", "error")
        return redirect(url_for("rewrites"))
    finally:
        db.close()


@app.route("/traceability")
@login_required
def traceability():
    user_id = session.get("user_id")
    db = SessionLocal()
    try:
        project = get_or_create_default_project(db, user_id or 1)
        project_id = project.id
        session["project_id"] = project_id
        metrics = compute_traceability_metrics(project_id)
        links = get_project_trace_links(project_id)
        return render_template(
            "traceability.html",
            title="Traceability Matrix",
            metrics=metrics,
            links=links,
        )
    finally:
        db.close()


@app.route("/traceability/link", methods=["POST"])
@login_required
def create_link():
    if not valid_csrf_token(
        session.get("csrf_token"),
        request.form.get("csrf_token"),
    ):
        flash("Invalid security token.", "error")
        return redirect(url_for("traceability"))

    project_id = session.get("project_id", 1)
    source_req_id = request.form.get("source_req_id", "").strip()
    target_req_id = request.form.get("target_req_id", "").strip()
    link_type = request.form.get("link_type", "tested_by").strip()
    description = request.form.get("description", "").strip()

    res = create_trace_link(project_id, source_req_id, target_req_id, link_type, description)
    if res.get("success"):
        flash("Trace link established successfully.", "success")
    else:
        flash(res.get("error", "Failed to create trace link."), "error")
    return redirect(url_for("traceability"))


@app.route("/traceability/link/<int:link_id>/delete", methods=["POST"])
@login_required
def delete_link(link_id):
    if not valid_csrf_token(
        session.get("csrf_token"),
        request.form.get("csrf_token"),
    ):
        flash("Invalid security token.", "error")
        return redirect(url_for("traceability"))

    if delete_trace_link(link_id):
        flash(f"Trace link #{link_id} deleted.", "success")
    else:
        flash(f"Trace link #{link_id} not found.", "error")
    return redirect(url_for("traceability"))


@app.route("/traceability/export")
@login_required
def export_traceability():
    project_id = session.get("project_id", 1)
    csv_data = export_traceability_csv(project_id)
    return send_file(
        io.BytesIO(csv_data.encode("utf-8")),
        as_attachment=True,
        download_name="traceability-matrix.csv",
        mimetype="text/csv",
    )


@app.route("/test-cases")
@login_required
def test_cases():
    project_id = session.get("project_id", 1)
    cases = get_project_test_cases(project_id)
    if not cases:
        analysis = get_current_analysis()
        if analysis and analysis.get("requirements"):
            cases = []
            for r in analysis.get("requirements", []):
                tc = generate_test_case_for_requirement(
                    r.get("id", "REQ-001"),
                    r.get("text", ""),
                    r.get("category", "Functional"),
                )
                cases.append({
                    "id": len(cases) + 1,
                    "req_id": tc["req_id"],
                    "req_text": r.get("text", ""),
                    "category": r.get("category", "Functional"),
                    "title": tc["title"],
                    "given_clause": tc["given_clause"],
                    "when_clause": tc["when_clause"],
                    "then_clause": tc["then_clause"],
                    "boundary_values": tc["boundary_values"],
                    "status": "DRAFT",
                })
    return render_template(
        "test_cases.html",
        title="Automated Test Cases",
        test_cases=cases,
    )


@app.route("/test-cases/generate", methods=["POST"])
@login_required
def generate_test_cases_route():
    if not valid_csrf_token(
        session.get("csrf_token"),
        request.form.get("csrf_token"),
    ):
        flash("Invalid security token.", "error")
        return redirect(url_for("test_cases"))

    analysis_id = session.get("analysis_id")
    project_id = session.get("project_id", 1)
    if analysis_id:
        created = generate_and_save_test_cases(analysis_id, project_id)
        flash(f"Generated {len(created)} draft test cases with boundary value partitions.", "success")
    else:
        flash("Generated draft test cases for active requirements.", "success")
    return redirect(url_for("test_cases"))


@app.route("/test-cases/export")
@login_required
def export_test_cases():
    project_id = session.get("project_id", 1)
    csv_data = export_test_cases_csv(project_id)
    return send_file(
        io.BytesIO(csv_data.encode("utf-8")),
        as_attachment=True,
        download_name="test-cases.csv",
        mimetype="text/csv",
    )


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
    trace_links = get_project_trace_links(project_id)
    test_cases_list = get_project_test_cases(project_id)

    return render_template(
        "report_preview.html",
        title="Quality Audit Report Preview",
        score=analysis.get("score", {}),
        requirements=analysis.get("requirements", []),
        exact_duplicates=analysis.get("exact_duplicates", []),
        semantic_duplicates=analysis.get("semantic_duplicates", []),
        conflicts=analysis.get("conflicts", []),
        trace_links=trace_links,
        test_cases=test_cases_list,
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
    test_cases_list = get_project_test_cases(project_id)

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
            test_cases=test_cases_list,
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


@app.route("/reports/xlsx")
@login_required
def download_excel_report():
    analysis = get_current_analysis()
    if not analysis:
        return redirect(url_for("analyze"))

    project_id = session.get("project_id", 1)
    trace_links = get_project_trace_links(project_id)
    test_cases_list = get_project_test_cases(project_id)

    data = report_xlsx(analysis, trace_links=trace_links, test_cases=test_cases_list)
    return send_file(
        io.BytesIO(data),
        as_attachment=True,
        download_name="requirements-quality-report.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.route("/reports/csv")
@login_required
def download_csv_report():
    analysis = get_current_analysis()
    if not analysis:
        return redirect(url_for("analyze"))

    csv_data = report_csv(analysis)
    return send_file(
        io.BytesIO(csv_data.encode("utf-8")),
        as_attachment=True,
        download_name="requirements-issues.csv",
        mimetype="text/csv",
    )


@app.route("/reports/json")
@login_required
def download_json_report():
    analysis = get_current_analysis()
    if not analysis:
        return redirect(url_for("analyze"))

    json_str = report_json(analysis)
    return send_file(
        io.BytesIO(json_str.encode("utf-8")),
        as_attachment=True,
        download_name="requirements-analysis.json",
        mimetype="application/json",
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


if __name__ == "__main__":
    app.run(
        debug=os.environ.get("FLASK_DEBUG") == "1"
    )
