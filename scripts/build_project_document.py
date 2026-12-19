"""Assemble report/PROJECT_DOCUMENT.md = report/project_document_main.md + WORK_LOG.md + NOTES.md + AI_LOG.md,
so the appendices are always verbatim copies of the logs.

Usage:
    python scripts/build_project_document.py
"""
from pathlib import Path


def main() -> None:
    parts = [Path("report/project_document_main.md").read_text(encoding="utf-8").rstrip()]
    for letter, title, path in (("A", "Research log (WORK_LOG.md)", "WORK_LOG.md"),
                                ("B", "Lab notebook (NOTES.md, newest entries first)", "NOTES.md"),
                                ("C", "AI-use log (AI_LOG.md)", "AI_LOG.md")):
        body = Path(path).read_text(encoding="utf-8").strip()
        body = "\n".join(("#" + line) if line.startswith("#") else line for line in body.splitlines())  # demote headings
        parts.append(f"\n\n---\n\n## Appendix {letter}. {title}\n\n{body}")
    Path("report/PROJECT_DOCUMENT.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("written report/PROJECT_DOCUMENT.md")


if __name__ == "__main__":
    main()
