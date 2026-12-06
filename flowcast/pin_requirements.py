"""Write requirements.txt pinned to the versions installed in THIS environment.

Run it inside the project venv, from the repo's flowcast/ folder:
    python pin_requirements.py

Only the project's direct dependencies are pinned (not every transitive
package), so the file stays readable. Anything not installed is reported
and the file is NOT written, so a half-empty requirements.txt is never saved.
"""
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# distribution names as pip knows them
DIRECT = [
    "pandas", "numpy", "scikit-learn", "xgboost", "statsmodels",
    "pyarrow", "joblib", "pyyaml", "matplotlib", "seaborn", "ipykernel", "torch",
    "streamlit", "plotly",
]

lines, missing = [], []
for name in DIRECT:
    try:
        lines.append(f"{name}=={version(name)}")
    except PackageNotFoundError:
        missing.append(name)

if missing:
    sys.exit(f"Not installed in this environment: {', '.join(missing)}\n"
             f"Install them (pip install {' '.join(missing)}) and rerun. Nothing written.")

py = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
out = Path("requirements.txt")
out.write_text(f"# Pinned from a working environment (Python {py}).\n"
               + "\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {out.resolve()} for Python {py}:")
print("\n".join(lines))
print(f"\nPut Python {sys.version_info.major}.{sys.version_info.minor} in the README prerequisites.")