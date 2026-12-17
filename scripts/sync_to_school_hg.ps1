<#
.SYNOPSIS
    Copies new commits from GitHub `main` into the school Mercurial repository.

.DESCRIPTION
    The school repository is a Mercurial copy of this Git project, created with
    `hg convert`. Every converted changeset stores its Git commit hash in the
    `convert_revision` extra. This script rebuilds that Git -> Mercurial map,
    then runs `hg convert` again, so each new Git commit on `main` becomes its own
    Mercurial changeset with the same message, author and date.

    The first new commit is attached on top of the school repo's current tip
    (the `.hgignore` import commit), so the history stays linear and needs no
    merge.

    The script never pushes. Review the result, then run `hg push` yourself.

.PARAMETER SchoolRepo
    Path to the school Mercurial working folder. Defaults to the only sibling
    folder of this repository that contains a `.hg` directory.

.PARAMETER Branch
    Git branch to sync from. Default: origin/main.

.PARAMETER DryRun
    Only list the Git commits that would be copied. Changes nothing.

.PARAMETER SkipFetch
    Do not run `git fetch` / `hg pull` first (for offline use).

.EXAMPLE
    .\scripts\sync_to_school_hg.ps1 -DryRun
    .\scripts\sync_to_school_hg.ps1
#>
[CmdletBinding()]
param(
    [string]$SchoolRepo,
    [string]$Branch = "origin/main",
    [switch]$DryRun,
    [switch]$SkipFetch
)

$ErrorActionPreference = "Stop"

function Invoke-Tool {
    # Runs a native command and throws if it fails. Returns its output lines.
    param([string]$Exe, [string[]]$Arguments)
    $output = & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "'$Exe $($Arguments -join ' ')' failed with exit code $LASTEXITCODE"
    }
    return $output
}

function Write-Step([string]$Text) { Write-Host "`n==> $Text" -ForegroundColor Cyan }

# --- Locate both repositories -------------------------------------------------
$GitRepo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if (-not $SchoolRepo) {
    $parent = Split-Path $GitRepo -Parent
    $candidates = @(Get-ChildItem -Path $parent -Directory |
        Where-Object { Test-Path (Join-Path $_.FullName ".hg") })
    if ($candidates.Count -ne 1) {
        throw "Could not pick the school repository automatically ($($candidates.Count) Mercurial folders next to $GitRepo). Pass -SchoolRepo <path>."
    }
    $SchoolRepo = $candidates[0].FullName
}
$SchoolRepo = (Resolve-Path $SchoolRepo).Path
if (-not (Test-Path (Join-Path $SchoolRepo ".hg"))) { throw "$SchoolRepo is not a Mercurial repository." }

Write-Host "Git project : $GitRepo"
Write-Host "School repo : $SchoolRepo"
Write-Host "Syncing     : $Branch"

foreach ($tool in "git", "hg") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "'$tool' is not on PATH." }
}

# --- Make sure both sides are up to date and the school folder is clean ------
if (-not $SkipFetch) {
    Write-Step "Fetching GitHub"
    Invoke-Tool git @("-C", $GitRepo, "fetch", "--quiet", "origin") | Out-Null
}

$hgDirty = Invoke-Tool hg @("-R", $SchoolRepo, "status", "--modified", "--added", "--removed", "--deleted")
if ($hgDirty) {
    throw "The school folder has uncommitted changes. Commit or revert them first:`n$($hgDirty -join "`n")"
}

if (-not $SkipFetch -and -not $DryRun) {
    Write-Step "Pulling the school server (hg pull)"
    Invoke-Tool hg @("-R", $SchoolRepo, "pull", "--quiet") | Out-Null
}

$heads = @(Invoke-Tool hg @("-R", $SchoolRepo, "heads", "default", "--template", "{node}\n"))
if ($heads.Count -ne 1) {
    throw "The school repo has $($heads.Count) heads on 'default'. Merge them first (hg merge), then rerun."
}
$hgTip = $heads[0].Trim()
$hgTipRev = [int](Invoke-Tool hg @("-R", $SchoolRepo, "log", "-r", "tip", "--template", "{rev}"))

# --- Rebuild the Git -> Mercurial map from the convert_revision extras -------
$mapLines = @(Invoke-Tool hg @("-R", $SchoolRepo, "log", "-r", "extra(convert_revision)",
        "--template", "{get(extras,'convert_revision')} {node}\n"))
if ($mapLines.Count -eq 0) { throw "No converted changesets found in the school repo; it was not made with hg convert." }

$gitToHg = @{}
foreach ($line in $mapLines) {
    $parts = $line.Trim() -split " "
    if ($parts.Count -eq 2) { $gitToHg[$parts[0]] = $parts[1] }
}

# Newest Git commit already present on the school repo's main line.
$lastSynced = (Invoke-Tool hg @("-R", $SchoolRepo, "log", "-r",
        "last(ancestors($hgTip) and extra(convert_revision))",
        "--template", "{get(extras,'convert_revision')}")).Trim()
$branchSha = (Invoke-Tool git @("-C", $GitRepo, "rev-parse", $Branch)).Trim()

Write-Host "Last synced : $($lastSynced.Substring(0,7))   GitHub: $($branchSha.Substring(0,7))"

& git -C $GitRepo merge-base --is-ancestor $lastSynced $branchSha
if ($LASTEXITCODE -ne 0) {
    throw "$Branch no longer contains $lastSynced (history was rewritten on GitHub?). Stopping; sync by hand."
}

$newCommits = @(Invoke-Tool git @("-C", $GitRepo, "log", "--reverse", "--format=%H %h %s",
        "$lastSynced..$branchSha") | Where-Object { $_ })
$newCommits = @($newCommits | Where-Object { -not $gitToHg.ContainsKey(($_ -split " ")[0]) })

if ($newCommits.Count -eq 0) {
    Write-Host "`nThe school repository is already up to date." -ForegroundColor Green
    return
}

Write-Step "$($newCommits.Count) commit(s) to copy"
$newCommits | ForEach-Object { $p = $_ -split " ", 3; Write-Host "  $($p[1]) $($p[2])" }

if ($DryRun) {
    Write-Host "`nDry run: nothing was changed." -ForegroundColor Yellow
    return
}

# --- Write the map files for hg convert ---------------------------------------
$work = Join-Path ([System.IO.Path]::GetTempPath()) ("driveguard-hg-sync-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $work | Out-Null
$revmap = Join-Path $work "shamap"
$splicemap = Join-Path $work "splicemap"
$utf8 = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllLines($revmap, [string[]]($gitToHg.GetEnumerator() | ForEach-Object { "$($_.Key) $($_.Value)" }), $utf8)

# If the school tip is a Mercurial-only commit (such as the .hgignore import),
# re-parent the new Git commits that sit on the last synced commit onto that tip.
$spliceArgs = @()
$tipIsConverted = "$(Invoke-Tool hg @("-R", $SchoolRepo, "log", "-r", $hgTip, "--template", "{get(extras,'convert_revision')}"))".Trim()
if (-not $tipIsConverted) {
    $splices = @()
    foreach ($entry in $newCommits) {
        $sha = ($entry -split " ")[0]
        $parents = @((Invoke-Tool git @("-C", $GitRepo, "rev-list", "--parents", "-n", "1", $sha)).Trim() -split " " | Select-Object -Skip 1)
        if ($parents -contains $lastSynced) {
            $newParents = $parents | ForEach-Object { if ($_ -eq $lastSynced) { $hgTip } else { $_ } }
            $splices += "$sha $($newParents -join ',')"
        }
    }
    if ($splices.Count -gt 0) {
        [System.IO.File]::WriteAllLines($splicemap, [string[]]$splices, $utf8)
        $spliceArgs = @("--splicemap", $splicemap)
    }
}

# --- Convert -------------------------------------------------------------------
Write-Step "Converting with hg convert"
try {
    $convertArgs = @("--config", "extensions.convert=", "convert", "--source-type", "git",
        "--dest-type", "hg", "--rev", $branchSha) + $spliceArgs + @($GitRepo, $SchoolRepo, $revmap)
    Invoke-Tool hg $convertArgs | ForEach-Object { Write-Host "  $_" }
}
finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}

$headsAfter = @(Invoke-Tool hg @("-R", $SchoolRepo, "heads", "default", "--template", "{rev}\n"))
if ($headsAfter.Count -ne 1) {
    Write-Warning "The school repo now has $($headsAfter.Count) heads on 'default'. Inspect with 'hg log -G' before pushing."
}

Invoke-Tool hg @("-R", $SchoolRepo, "update", "--quiet", "--clean", "tip") | Out-Null

Write-Step "New changesets in the school repo"
Invoke-Tool hg @("-R", $SchoolRepo, "log", "-r", "$($hgTipRev + 1):tip",
    "--template", "  {rev}  {date|shortdate}  {desc|firstline}\n") | Write-Host

Write-Host "`nDone. Nothing was pushed. Review it, then upload with:" -ForegroundColor Green
Write-Host "  hg -R `"$SchoolRepo`" push"
