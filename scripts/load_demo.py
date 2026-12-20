"""Load a demo requirement set into an empty ReqVerify project in one command."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis_service import analyze_requirements
from auth_service import ensure_default_user
from database import Project, SessionLocal, User, init_db, save_analysis_to_db
from traceability_service import sync_automatic_trace_links


def load_demo_file(demo_path: Path, project_name: str, username: str = "") -> int:
    init_db()
    ensure_default_user()
    lines = [
        line.strip()
        for line in demo_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"Demo file {demo_path} is empty.")

    analysis_data = analyze_requirements(lines, run_semantic=True, enable_nli=True)

    db = SessionLocal()
    try:
        user = None
        if username:
            user = db.query(User).filter(User.username == username).first()
        if user is None:
            user = db.query(User).order_by(User.id.asc()).first()
        if user is None:
            raise RuntimeError("No user found. Set REQVERIFY_ADMIN_USER and REQVERIFY_ADMIN_PASSWORD in .env first.")

        project = Project(
            owner_id=user.id,
            name=project_name,
            description=f"Demo loaded from {demo_path.name}",
        )
        db.add(project)
        db.flush()

        db_analysis = save_analysis_to_db(
            db,
            user_id=user.id,
            project_id=project.id,
            analysis_data=analysis_data,
        )
        sync_automatic_trace_links(db, project.id, analysis_data)
        db.commit()
        return db_analysis.id
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description="Load a demo requirement set into ReqVerify.")
    parser.add_argument("demo_file", help="Path to demo file (e.g. demo/exam_20.txt)")
    parser.add_argument("--project", default="Demo Project", help="Project name to create")
    parser.add_argument("--user", default="", help="Owner username (defaults to first user)")
    args = parser.parse_args()

    p = Path(args.demo_file)
    if not p.is_absolute():
        p = ROOT / p
    analysis_id = load_demo_file(p, args.project, args.user)
    print(f"Loaded {p.name} into project '{args.project}' (analysis_id={analysis_id}).")


if __name__ == "__main__":
    main()
