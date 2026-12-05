"""Shared core of tools/submit.sh and tools/submit.ps1 (do not call it directly; use those).

Checks the arguments, runs your train_predict.py (or train_predict.R) on the public test features
the same way the offline re-run does (inside a fresh copy of the track folder), checks runtime and
output, and writes  submissions/<track>/<handle>_<model>_<timestamp>/  with train_predict.py (or
train_predict.R), predictions.csv and meta.json. Opening the pull request is done by the calling
shell script.

Needs only Python 3.9+ and pandas (plus whatever your own script imports). For an R script also R
with Rscript: on PATH, in env RSCRIPT, or in the default Windows folder C:\\Program Files\\R.
"""
import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRACKS = {  # track -> (public test features, id columns, prediction column)
    "track-1-aging": ("test.csv", ["row_id"], "risk"),
    "track-2-cancer": ("cells_test.parquet", ["cell_id", "drug_id"], "prediction"),
}
FAMILIES = ("claude", "gpt", "gemini", "other")
HANDLE_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._:+/()\-]{0,79}$")
TIME_LIMIT_S = 30
MAX_BYTES = 10 * 1024 * 1024
MAX_ABS = 1e6


def fail(msg: str):
    print(f"submit: ERROR - {msg}", file=sys.stderr)
    sys.exit(1)


def validate_meta(meta: dict) -> dict:
    if not HANDLE_RE.match(meta["handle"]):
        fail("--handle must be a GitHub username (letters, digits, '-', at most 39 characters)")
    if meta["model_family"] not in FAMILIES:
        fail(f"--model-family must be one of: {', '.join(FAMILIES)}")
    if not MODEL_NAME_RE.match(meta["model_name"]):
        fail("--model-name must be 1-80 characters of letters, digits, space and ._:+/()-")
    return meta


# Hidden-table guard: the script must learn from the training files, not carry answers inside it.
SCRIPT_MAX_BYTES = 64_000
_SUSPICIOUS = [
    (r"\b(zlib|lzma|bz2|gzip|base64|binascii|marshal|pickle|codecs|ctypes|memDecompress|rawToChar|base64enc)\b",
     "decoding / binary module"),
    (r"\b(exec|eval|compile|__import__)\s*\(", "dynamic code execution"),
    (r"[A-Za-z0-9+/=]{200,}", "long encoded string"),
    (r"(?:-?\d+(?:\.\d+)?\s*,\s*){200,}", "long list of literal numbers"),
    (r"(?:\\x[0-9a-fA-F]{2}){50,}", "long byte string"),
]


def script_problems(text: str) -> list:
    """Reasons a script could be hiding a lookup table (empty list = fine)."""
    import re as _re
    found = []
    size = len(text.encode("utf-8"))
    if size > SCRIPT_MAX_BYTES:
        found.append(f"script is {size} bytes (limit {SCRIPT_MAX_BYTES})")
    for pat, why in _SUSPICIOUS:
        if _re.search(pat, text):
            found.append(why)
    # many short opaque strings add up to a table too (e.g. hex or base-36 chunks)
    opaque = sum(len(t) for t in _re.findall(r"[\"']([A-Za-z0-9+/=_-]{12,})[\"']", text)
                 if not _re.fullmatch(r"[a-z_]+|[A-Z_]+|[a-z][a-z0-9_]*", t))
    if opaque > 600:
        found.append(f"{opaque} characters of opaque string data")
    return found


def entry_name(script: Path) -> str:
    """Name the script gets in the submission folder: train_predict.py or train_predict.R."""
    ext = script.suffix.lower()
    if ext == ".py":
        return "train_predict.py"
    if ext == ".r":
        return "train_predict.R"
    fail("--script must be a Python (.py) or R (.R) file")


def find_rscript() -> str:
    exe = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if not exe:
        hits = sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe"))
        exe = hits[-1] if hits else None
    if not exe:
        fail("Rscript not found. Install R (https://cran.r-project.org) or set RSCRIPT to the Rscript program")
    return exe


def run_script(track: str, script: Path, work: Path) -> tuple:
    """Run the script like Stage 2 does: fresh copy of the track folder, script as train_predict.py/.R.
    The measured time includes the Python / R start-up, like in Stage 2."""
    src = REPO / "tracks" / track
    features = TRACKS[track][0]
    for f in src.iterdir():
        if f.is_file() and f.name != "predictions.csv":
            shutil.copy2(f, work / f.name)
    name = entry_name(script)
    shutil.copy2(script, work / name)
    exe = [find_rscript(), "--vanilla"] if name.endswith(".R") else [sys.executable]
    out = work / "_out.csv"
    t0 = time.perf_counter()
    try:
        r = subprocess.run([*exe, name, str(work / features), str(out)], cwd=work,
                           capture_output=True, text=True, errors="replace", timeout=TIME_LIMIT_S)
    except subprocess.TimeoutExpired:
        fail(f"{name} did not finish within {TIME_LIMIT_S} s (the offline re-run would reject it)")
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        fail(f"{name} exited with code {r.returncode}:\n{(r.stderr or r.stdout).strip()[-1500:]}")
    if not out.is_file():
        fail(f"{name} did not write the output file given as its 2nd argument")
    return out, dt


def check_predictions(track: str, out: Path) -> "pandas.DataFrame":
    """Return the rows of sample_submission.csv (same order) with the script's predictions as text."""
    import pandas as pd
    _, ids, col = TRACKS[track]
    sample = pd.read_csv(REPO / "tracks" / track / "sample_submission.csv", dtype=str, usecols=ids)
    try:
        pred = pd.read_csv(out, dtype=str, keep_default_na=False)
    except Exception as e:
        fail(f"output is not a readable CSV file: {e}")
    if sorted(pred.columns) != sorted(ids + [col]):
        fail(f"output must have exactly the columns {ids + [col]}, got {list(pred.columns)[:10]}")
    if pred.duplicated(ids).any():
        fail(f"output contains duplicate {'/'.join(ids)} rows")
    m = sample.merge(pred, on=ids, how="left", validate="1:1")
    missing = int(m[col].isna().sum())
    if missing:
        fail(f"{missing} of the {len(sample)} required rows of sample_submission.csv are missing in the output")
    if track == "track-1-aging" and len(pred) != len(sample):
        fail(f"output has {len(pred)} rows, expected exactly the {len(sample)} row_ids of the features file")
    values = pd.to_numeric(m[col].str.strip(), errors="coerce")
    bad = int((~values.map(math.isfinite)).sum())      # NaN (also from text) and +-Inf
    if bad:
        fail(f"{bad} predictions are NaN, infinite or not numbers")
    if (values.abs() > MAX_ABS).any():
        fail(f"predictions must be between -{MAX_ABS:g} and {MAX_ABS:g}")
    if values.nunique() < 2:
        fail("all predictions are identical")
    return m[ids + [col]]


def main():
    ap = argparse.ArgumentParser(prog="submit", description="Check a CellCrack submission and open the pull request.")
    ap.add_argument("--track", required=True, choices=sorted(TRACKS))
    ap.add_argument("--script", required=True, help="path to your train_predict.py or train_predict.R")
    ap.add_argument("--handle", required=True, help="your GitHub username (must be the one that opens the pull request)")
    ap.add_argument("--model-family", required=True, help="claude | gpt | gemini | other")
    ap.add_argument("--model-name", required=True, help="exact name of the AI model that wrote the code")
    ap.add_argument("--dry-run", action="store_true", help="do everything except git and the pull request")
    ap.add_argument("--result-file", help=argparse.SUPPRESS)     # the shell wrapper reads the folder path from here
    a = ap.parse_args()

    meta = validate_meta({"handle": a.handle, "model_family": a.model_family, "model_name": a.model_name})
    script = Path(a.script).resolve()
    if not script.is_file():
        fail(f"script not found: {a.script}")
    name = entry_name(script)
    bad = script_problems(script.read_text(encoding="utf-8", errors="replace"))
    if bad:
        fail("the script looks like it may carry precomputed answers (" + "; ".join(bad) + "). "
             "Models must learn from the training files only. See RULES in agent.txt.")
    try:
        import pandas  # noqa: F401
    except ImportError:
        fail("this tool needs pandas:  python -m pip install pandas pyarrow")

    with tempfile.TemporaryDirectory(prefix="cellcrack-submit-") as d:
        print(f"submit: running {script.name} on the public test features of {a.track} ...", flush=True)
        out, dt = run_script(a.track, script, Path(d))
        table = check_predictions(a.track, out)
        slug = re.sub(r"[^a-z0-9]+", "-", a.model_name.lower()).strip("-") or "model"
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        folder = REPO / "submissions" / a.track / f"{a.handle}_{slug}_{ts}"
        folder.mkdir(parents=True, exist_ok=False)
        shutil.copy2(script, folder / name)
        table.to_csv(folder / "predictions.csv", index=False, lineterminator="\n")
        (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    size = (folder / "predictions.csv").stat().st_size
    if size >= MAX_BYTES:
        shutil.rmtree(folder)
        fail("predictions.csv must be smaller than 10 MB (write fewer decimals)")
    rel = folder.relative_to(REPO).as_posix()
    print(f"submit: OK - {len(table)} predictions, runtime {dt:.1f} s (limit {TIME_LIMIT_S} s)")
    print(f"submit: wrote {rel}/ ({name}, predictions.csv, meta.json)")
    if a.result_file:
        Path(a.result_file).write_text(rel, encoding="utf-8")


if __name__ == "__main__":
    main()
