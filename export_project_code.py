
from pathlib import Path

ROOT = Path(__file__).parent
OUTPUT = ROOT / "project_code_dump.txt"

INCLUDE_EXTENSIONS = {
    ".py", ".html", ".htm", ".css", ".js", ".jsx",
    ".ts", ".tsx", ".json", ".yaml", ".yml", ".toml",
    ".sql", ".md"
}

IGNORE_DIRS = {
    ".git", ".venv", "venv", "env", "__pycache__",
    "node_modules", "dist", "build", ".idea"
}

IGNORE_FILES = {
    "project_code_dump.txt",
    "export_project_code.py",
    ".env",
    "package-lock.json"
}

with OUTPUT.open("w", encoding="utf-8") as out:
    out.write("REQVERIFY PROJECT CODE EXPORT\n")

    for file in sorted(ROOT.rglob("*")):

        if not file.is_file():
            continue

        if any(part in IGNORE_DIRS for part in file.parts):
            continue

        if file.name in IGNORE_FILES:
            continue

        if file.suffix.lower() not in INCLUDE_EXTENSIONS:
            continue

        try:
            content = file.read_text(
                encoding="utf-8",
                errors="replace"
            )

            out.write("\n\n" + "=" * 80 + "\n")
            out.write(f"FILE: {file.relative_to(ROOT)}\n")
            out.write("=" * 80 + "\n\n")
            out.write(content)

        except Exception as error:
            out.write(f"\nERROR READING {file}: {error}\n")

print(f"Export completed successfully!")
print(f"File created: {OUTPUT}")
