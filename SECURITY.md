# Security

CellCrack asks you to run a little code on your own computer. Here is exactly what runs, so you or your AI assistant can check it before running anything.

## Nothing on your computer: GitHub Codespaces

Open [codespaces.new/cellcrack/cellcrack](https://codespaces.new/cellcrack/cellcrack) and everything below runs on a separate GitHub machine in your browser, with no access to your own files. Free GitHub accounts get 60 hours a month; a CellCrack run takes seconds. Inside a Codespace the first real submit asks you once to confirm your GitHub login in the browser (a link and a short code), because the automatic Codespaces token cannot open pull requests from your fork.

## What runs on your computer

| File | Lines | What it does |
|---|---|---|
| `tracks/<track>/baseline.py` | ~75 | Reads the CSV / Parquet files in the track folder, fits a small model, writes `predictions.csv`. |
| `tools/prepare_submission.py` | ~175 | Copies your `train_predict.py` (or `.R`) into a temporary folder, runs it once with a 30 s limit, checks the output, writes `submissions/<track>/<folder>/`. |
| `tools/submit.ps1` / `tools/submit.sh` | ~110 / ~75 | Calls `prepare_submission.py`, then (without `--dry-run`) uses `git` and `gh` to fork the repository and open one pull request. |
| `train_predict.py` / `.R` | yours | The model you or your AI assistant write. Read it like any other code. |

## What it does not do

- No downloads, no installs, no network connections in the Python / R code. The repository code imports only `numpy`, `pandas` and the Python standard library.
- No writes outside the cloned folder, except a temporary folder for the timed test run.
- No passwords, tokens, API keys or personal data. Submitting uses your existing `gh auth login`; the scripts never ask for, read or store a token.
- Data files are plain CSV and Parquet. No pickle files, no executables.

## The only online step

`tools/submit.*` without `--dry-run`: forks `cellcrack/cellcrack` to your GitHub account (once) and opens one pull request containing your `train_predict.py` / `.R`, `predictions.csv` and `meta.json`. Nothing else is uploaded.

## Scoring side

The scorer never runs your code on a server that holds test labels. It reads only `predictions.csv` and `meta.json` from the pull request. Top runs are re-run offline in a container with no network access.

## Found a problem?

Open an issue on GitHub. Please do not include personal data.
