#!/usr/bin/env pwsh
# One-click full-site build (Windows / PowerShell).
# Produces ./dist with the VitePress site at the root and the Gallery under ./dist/gallery.
$ErrorActionPreference = 'Stop'

# Move to the repository root (this script lives in ./scripts).
$repoRoot = Split-Path $PSScriptRoot -Parent
Set-Location $repoRoot
$distPath = Join-Path $repoRoot 'dist'

Write-Host '==> Cleaning dist/' -ForegroundColor Cyan
if (Test-Path -LiteralPath $distPath) { Remove-Item -LiteralPath $distPath -Recurse -Force }

Write-Host '==> Building VitePress site (-> dist/)' -ForegroundColor Cyan
npm run docs:build
if ($LASTEXITCODE -ne 0) { throw "Documentation build failed (exit code $LASTEXITCODE)." }

Write-Host '==> Building Gallery & demo apps (-> dist/gallery/)' -ForegroundColor Cyan
cargo xtask build-gallery --release
if ($LASTEXITCODE -ne 0) { throw "Gallery build failed (exit code $LASTEXITCODE)." }

Write-Host '==> Checking Gallery artifacts' -ForegroundColor Cyan
node scripts/check-doc-site.mjs dist --gallery-only
if ($LASTEXITCODE -ne 0) { throw "Gallery artifact check failed (exit code $LASTEXITCODE)." }

Write-Host ''
Write-Host 'Done. Full site is in ./dist' -ForegroundColor Green
Write-Host '  - Docs site : dist/index.html'
Write-Host '  - Gallery   : dist/gallery/index.html'
Write-Host 'Preview locally with: npm run docs:serve (serves dist/ without rebuilding)'
