# CellCrack submit tool (Windows PowerShell 5.1+ / PowerShell 7). Run from anywhere inside your clone:
#
#   tools\submit.ps1 --track <track-1-aging|track-2-cancer> --script <train_predict.py|train_predict.R> `
#                    --handle <github user> --model-family <claude|gpt|gemini|other> `
#                    --model-name <exact model name> [--dry-run]
#
# 1. runs your script on the public test features (30 s limit) and checks the output
# 2. creates submissions\<track>\<handle>_<model>_<timestamp>\ (train_predict.py or .R, predictions.csv, meta.json)
# 3. unless --dry-run: commits ONLY that folder on a new branch, pushes it to your fork and opens
#    the pull request with the GitHub CLI.
#
# Uses your existing `gh auth login`. It never asks for, reads or stores a personal access token.
# If scripts are blocked:  powershell -ExecutionPolicy Bypass -File tools\submit.ps1 ...
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot

function Die([string]$msg) { [Console]::Error.WriteLine("submit: ERROR - $msg"); exit 1 }
function Have([string]$cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
# native commands: stderr must not become a terminating error in PowerShell 5.1
function Run-Quiet([scriptblock]$block) {
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try { $out = & $block 2>$null; return [pscustomobject]@{ Ok = ($LASTEXITCODE -eq 0); Out = $out } }
    finally { $ErrorActionPreference = $old }
}

# accept both --track and -Track style; quote values with spaces as usual
$Fwd = @(); $Dry = $false; $Handle = ''; $Track = ''; $prev = ''
foreach ($a in $args) {
    $s = [string]$a
    if ($s -match '^-{1,2}(track|script|handle|model-family|modelfamily|model-name|modelname|dry-run|dryrun)$') {
        $s = '--' + $Matches[1].ToLower()
        if ($s -eq '--modelfamily') { $s = '--model-family' }
        if ($s -eq '--modelname') { $s = '--model-name' }
        if ($s -eq '--dryrun') { $s = '--dry-run' }
    }
    if ($s -eq '--dry-run') { $Dry = $true }
    if ($prev -eq '--handle') { $Handle = $s }
    if ($prev -eq '--track') { $Track = $s }
    $Fwd += $s; $prev = $s
}

$Py = $env:PYTHON
if (-not $Py) {
    foreach ($c in 'python', 'python3', 'py') {
        if (Have $c) {
            $r = Run-Quiet { & $c -c 'import sys; sys.exit(sys.version_info < (3, 9))' }
            if ($r.Ok) { $Py = $c; break }
        }
    }
}
if (-not $Py) { Die 'Python 3.9+ not found (set the PYTHON environment variable to your interpreter)' }

if (-not $Dry) {   # fail early, before the 30 s run
    if (-not (Have 'git')) { Die 'git not found' }
    if (-not (Have 'gh')) { Die 'GitHub CLI (gh) not found - install it from https://cli.github.com or use --dry-run' }
    if (-not (Run-Quiet { gh auth status }).Ok) { Die "GitHub CLI is not logged in. Ask the user to run 'gh auth login' (never ask for a token), then retry." }
    $r = Run-Quiet { gh api user --jq .login }
    if (-not $r.Ok) { Die 'could not read your GitHub login from gh' }
    $Login = ([string]$r.Out).Trim()
    if ($Login.ToLower() -ne $Handle.ToLower()) { Die "--handle '$Handle' is not the logged-in GitHub user '$Login' (the scorer would reject the pull request)" }
}

$Result = [System.IO.Path]::GetTempFileName()
try {
    $ErrorActionPreference = 'Continue'
    & $Py (Join-Path $Repo 'tools\prepare_submission.py') @Fwd --result-file $Result
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { exit $code }
    $Rel = (Get-Content -Raw -Encoding UTF8 $Result).Trim()
} finally { Remove-Item -Force $Result -ErrorAction SilentlyContinue }
if (-not $Rel) { Die 'no submission folder was created' }

if ($Dry) {
    Write-Output "submit: dry run - no git commit, no pull request. Folder: $Rel"
    exit 0
}

function Git-Step { $ErrorActionPreference = 'Continue'; & git @args; if ($LASTEXITCODE -ne 0) { Die "git $($args -join ' ') failed" }; $ErrorActionPreference = 'Stop' }

Set-Location $Repo
$Name = Split-Path -Leaf $Rel
$Branch = "submit/$Track/$Name"
Git-Step fetch -q origin
$r = Run-Quiet { git symbolic-ref -q --short refs/remotes/origin/HEAD }
$Base = if ($r.Ok -and $r.Out) { ([string]$r.Out).Trim() } else { 'origin/main' }
$r = Run-Quiet { gh repo view --json nameWithOwner --jq .nameWithOwner }
if (-not $r.Ok) { Die 'could not read the repository name from gh' }
$Upstream = ([string]$r.Out).Trim()
Git-Step checkout -q -b $Branch $Base
Git-Step add -- $Rel
Git-Step commit -q -m "Submission: $Track $Name" -- $Rel

$Remote = 'origin'
if ($Upstream.Split('/')[0].ToLower() -ne $Login.ToLower()) {
    $Remote = 'fork'      # no push rights on the main repository: push to your own fork
    $RepoName = $Upstream.Split('/')[1]
    if (-not (Run-Quiet { gh repo view "$Login/$RepoName" }).Ok) {
        if (-not (Run-Quiet { gh repo fork $Upstream --clone=false --default-branch-only }).Ok) { Die 'could not create your fork (gh repo fork)' }
    }
    if (-not (Run-Quiet { git remote get-url fork }).Ok) {
        Git-Step remote add fork "https://github.com/$Login/$RepoName.git"
    }
}
Git-Step push -q -u $Remote $Branch
$ErrorActionPreference = 'Continue'
gh pr create --repo $Upstream --base ($Base -replace '^origin/', '') --head "${Login}:$Branch" `
    --title "Submission: $Track $Name" `
    --body "Automated CellCrack submission for ``$Track``. The scorer bot will comment the score."
if ($LASTEXITCODE -ne 0) { Die 'gh pr create failed' }
Git-Step checkout -q -
Write-Output 'submit: pull request opened. The score appears as a comment on it within seconds.'
