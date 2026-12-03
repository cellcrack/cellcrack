#!/usr/bin/env bash
# CellCrack submit tool (bash). Run from anywhere inside your clone:
#
#   tools/submit.sh --track <track-1-aging|track-2-cancer> --script <train_predict.py|train_predict.R> \
#                   --handle <github user> --model-family <claude|gpt|gemini|other> \
#                   --model-name <exact model name> [--dry-run]
#
# 1. runs your script on the public test features (30 s limit) and checks the output
# 2. creates submissions/<track>/<handle>_<model>_<timestamp>/ (train_predict.py or .R, predictions.csv, meta.json)
# 3. unless --dry-run: commits ONLY that folder on a new branch, pushes it to your fork and opens
#    the pull request with the GitHub CLI.
#
# Uses your existing `gh auth login`. It never asks for, reads or stores a personal access token.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
die() { echo "submit: ERROR - $*" >&2; exit 1; }

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys; sys.exit(sys.version_info < (3, 9))" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
[ -n "$PY" ] || die "Python 3.9+ not found (set the PYTHON environment variable to your interpreter)"

DRY=0; HANDLE=""; TRACK=""; prev=""
for a in "$@"; do
  [ "$a" = "--dry-run" ] && DRY=1
  [ "$prev" = "--handle" ] && HANDLE="$a"
  [ "$prev" = "--track" ] && TRACK="$a"
  prev="$a"
done

if [ "$DRY" = 0 ]; then   # fail early, before the 30 s run
  command -v git >/dev/null 2>&1 || die "git not found"
  command -v gh >/dev/null 2>&1 || die "GitHub CLI (gh) not found - install it from https://cli.github.com or use --dry-run"
  if [ "${CODESPACES:-}" = "true" ]; then
    # The automatic Codespaces token can only read this repository. Use the user's own GitHub login
    # instead (one browser confirmation, once per Codespace). Nothing is typed into this terminal.
    unset GITHUB_TOKEN GH_TOKEN
    if ! gh auth status >/dev/null 2>&1; then
      echo "submit: one-time GitHub login for this Codespace. Open the link below and enter the code shown."
      gh auth login -h github.com -p https -w -s repo || die "GitHub login did not finish"
    fi
    gh auth setup-git -h github.com >/dev/null 2>&1 || true
  fi
  gh auth status >/dev/null 2>&1 || die "GitHub CLI is not logged in. Ask the user to run 'gh auth login' (never ask for a token), then retry."
  LOGIN="$(gh api user --jq .login)" || die "could not read your GitHub login from gh"
  [ "$(printf %s "$LOGIN" | tr '[:upper:]' '[:lower:]')" = "$(printf %s "$HANDLE" | tr '[:upper:]' '[:lower:]')" ] \
    || die "--handle '$HANDLE' is not the logged-in GitHub user '$LOGIN' (the scorer would reject the pull request)"
fi

RESULT="$(mktemp)"; trap 'rm -f "$RESULT"' EXIT
"$PY" "$REPO/tools/prepare_submission.py" "$@" --result-file "$RESULT"
REL="$(cat "$RESULT")"
[ -n "$REL" ] || die "no submission folder was created"

if [ "$DRY" = 1 ]; then
  echo "submit: dry run - no git commit, no pull request. Folder: $REL"
  exit 0
fi

cd "$REPO"
NAME="$(basename "$REL")"
BRANCH="submit/$TRACK/$NAME"
git fetch -q origin
BASE="$(git symbolic-ref -q --short refs/remotes/origin/HEAD || echo origin/main)"
UPSTREAM="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
git checkout -q -b "$BRANCH" "$BASE"
git add -- "$REL"
git commit -q -m "Submission: $TRACK $NAME" -- "$REL"

REMOTE=origin
if [ "$(printf %s "${UPSTREAM%%/*}" | tr '[:upper:]' '[:lower:]')" != "$(printf %s "$LOGIN" | tr '[:upper:]' '[:lower:]')" ]; then
  REMOTE=fork      # no push rights on the main repository: push to your own fork
  REPONAME="${UPSTREAM#*/}"
  gh repo view "$LOGIN/$REPONAME" >/dev/null 2>&1 || gh repo fork "$UPSTREAM" --clone=false --default-branch-only >/dev/null
  git remote get-url fork >/dev/null 2>&1 || git remote add fork "https://github.com/$LOGIN/$REPONAME.git"
fi
git push -q -u "$REMOTE" "$BRANCH"
gh pr create --repo "$UPSTREAM" --base "${BASE#origin/}" --head "$LOGIN:$BRANCH" \
  --title "Submission: $TRACK $NAME" \
  --body "Automated CellCrack submission for \`$TRACK\`. The scorer bot will comment the score."
git checkout -q -
echo "submit: pull request opened. The score appears as a comment on it within seconds."
