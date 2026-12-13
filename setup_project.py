"""Creates the folder structure for the Cafe Sales Analysis project.

Run it ONCE from inside the empty project folder:
    python setup_project.py

It is safe to run again: it never overwrites a file that already exists.
"""
from pathlib import Path

PROJECT_NAME = "Cafe Sales Analysis"

# Folders (a .gitkeep file is added so Git keeps empty folders)
FOLDERS = [
    "data/raw",        # original data, never edited
    "data/processed",  # cleaned data created by our code
    "notebooks",       # Jupyter notebooks (audit, cleaning, EDA)
    "src",             # reusable Python code (cleaning functions)
    "app",             # Streamlit dashboard
    "assets",          # logo and screenshots
    "reports",         # charts and the final report
]

GITIGNORE = """\
# Virtual environment (never upload)
venv/
.venv/

# Python cache
__pycache__/
*.pyc

# Jupyter
.ipynb_checkpoints/

# Secrets and system files
.env
.DS_Store
Thumbs.db
"""

REQUIREMENTS = """\
pandas
numpy
matplotlib
seaborn
plotly
streamlit
openpyxl
ipykernel
"""

README = f"""\
# {PROJECT_NAME}

End-to-end data analysis project: data cleaning, EDA, insights and an
interactive Streamlit dashboard.

(Full README is written in Stage 11.)
"""


def write_if_missing(path: Path, text: str) -> None:
    """Create a file only if it does not exist yet."""
    if path.exists():
        print(f"  skipped (already exists): {path}")
    else:
        path.write_text(text, encoding="utf-8")
        print(f"  created: {path}")


def main() -> None:
    root = Path.cwd()
    print(f"Setting up '{PROJECT_NAME}' in: {root}\n")

    for folder in FOLDERS:
        path = root / folder
        path.mkdir(parents=True, exist_ok=True)
        write_if_missing(path / ".gitkeep", "")

    write_if_missing(root / "src" / "__init__.py", "")
    write_if_missing(root / ".gitignore", GITIGNORE)
    write_if_missing(root / "requirements.txt", REQUIREMENTS)
    write_if_missing(root / "README.md", README)

    print("\nDone. Next: copy dirty_cafe_sales.csv into data/raw/")


if __name__ == "__main__":
    main()
