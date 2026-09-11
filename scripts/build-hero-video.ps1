<#
.SYNOPSIS
    Capture a showcase through Myth and encode a WebM, PNG poster and JPEG cover.
.DESCRIPTION
    Each scene maintains a small Rust adapter; frame rendering and encoding are shared.
    Outputs go to target/showcase-media/<Scene> unless -OutputDirectory is supplied.
    -Homepage explicitly writes docs/public/media/demo.webm and docs/public/images/hero.*.
    -SkipRender requires matching capture manifests, settings and source/asset hashes.
#>
[CmdletBinding()]
param(
    [ValidatePattern('^[a-z][a-z0-9_]*$')][string]$Scene = 'myth_orrery',
    [ValidatePattern('^([a-z][a-z0-9_-]*)?$')][string]$Preset = '',
    [switch]$SkipRender,
    [switch]$Opaque,
    [switch]$Homepage,
    [string]$OutputDirectory,
    [string]$CaptureDirectory,
    [string]$Ffmpeg = 'ffmpeg',
    [ValidateRange(128, 4096)][int]$Size = 1024,
    [ValidateRange(128, 4096)][int]$OutputSize = 768,
    [ValidateRange(1, 240)][int]$Fps = 30,
    [ValidateRange(0, 86400)][double]$PosterTime = 1.5,
    [ValidateRange(1, 256)][int]$Warmup = 16
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $Preset) {
    $Preset = switch ($Scene) {
        'prism_folio' { 'day' }
        'lantern_court' { 'night' }
        'lumen_tides' { 'tide' }
        'memory_grove' { 'canopy' }
        default { 'cinematic' }
    }
}

function Assert-Near($Actual, [double]$Expected, [string]$Label) {
    if ($null -eq $Actual -or ([double]::IsNaN([double]$Actual) -or [double]::IsInfinity([double]$Actual)) -or
        [math]::Abs([double]$Actual - $Expected) -gt 0.0001) {
        throw "$Label does not match this request; render again without -SkipRender."
    }
}

function Read-Capture([string]$Directory, [bool]$Transparent, [double]$StartTime) {
    $path = Join-Path $Directory 'capture.json'
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing $path; render before using -SkipRender." }
    $manifest = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
    if ($manifest.schema_version -ne 2 -or $manifest.scene -ne $Scene -or
        $manifest.preset -ne $Preset -or $manifest.transparent -ne $Transparent -or
        $manifest.pattern -ne 'frame_%04d.png') {
        throw "Capture identity/settings mismatch in $path; render again without -SkipRender."
    }
    Assert-Near $manifest.width $Size 'Capture width'
    Assert-Near $manifest.height $Size 'Capture height'
    Assert-Near $manifest.fps $Fps 'Capture FPS'
    Assert-Near $manifest.start_time $StartTime 'Capture start time'
    Assert-Near $manifest.warmup $Warmup 'Capture warmup'
    if ($manifest.frames -le 0 -or $manifest.loop_seconds -le 0 -or
        ([double]::IsNaN([double]$manifest.loop_seconds) -or [double]::IsInfinity([double]$manifest.loop_seconds)) -or
        @($manifest.source_inputs).Count -lt 2) {
        throw "Incomplete capture manifest in $path."
    }
    foreach ($inputFile in $manifest.source_inputs) {
        if (-not (Test-Path -LiteralPath $inputFile.path -PathType Leaf) -or
            (Get-FileHash -LiteralPath $inputFile.path -Algorithm SHA256).Hash -ne $inputFile.sha256) {
            throw "Capture source changed: $($inputFile.path). Render again without -SkipRender."
        }
    }
    for ($i = 0; $i -lt $manifest.frames; $i++) {
        if (-not (Test-Path -LiteralPath (Join-Path $Directory ('frame_{0:D4}.png' -f $i)))) {
            throw "Capture frame $i is missing in $Directory."
        }
    }
    return $manifest
}

Push-Location $repoRoot
try {
    if ($Homepage -and $OutputDirectory) { throw 'Use either -Homepage or -OutputDirectory.' }
    $ffmpegCmd = Get-Command $Ffmpeg -CommandType Application -ErrorAction SilentlyContinue
    if (-not $ffmpegCmd) { throw 'FFmpeg is required. Add it to PATH or pass -Ffmpeg <executable>.' }
    $ffmpegPath = $ffmpegCmd.Source
    if (-not $CaptureDirectory) { $CaptureDirectory = Join-Path $repoRoot "target/showcase-captures/$Scene" }
    if (-not $OutputDirectory) { $OutputDirectory = Join-Path $repoRoot "target/showcase-media/$Scene" }
    $backgroundArgument = if ($Opaque) { '--opaque' } else { '--transparent' }
    $framesDir = Join-Path $CaptureDirectory 'frames'
    $coverDir = Join-Path $CaptureDirectory 'cover'

    if (-not $SkipRender) {
        $buildArguments = @('build', '--release', '--example', 'hero_capture')
        if ($Scene -eq 'memory_grove') { $buildArguments += @('--features', '3dgs') }
        if ($Scene -eq 'lumen_tides') { $buildArguments += @('--features', 'gltf-meshopt') }
        cargo @buildArguments
        if ($LASTEXITCODE -ne 0) { throw 'hero_capture build failed' }
        $metadata = cargo metadata --no-deps --format-version 1 | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0) { throw 'Could not locate the Cargo target directory' }
        $suffix = if ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT) { '.exe' } else { '' }
        $capture = Join-Path $metadata.target_directory "release/examples/hero_capture$suffix"
        & $capture --scene $Scene --size $Size --frames 0 --fps $Fps --time 0 `
            $backgroundArgument --preset $Preset --warmup $Warmup --output $framesDir
        if ($LASTEXITCODE -ne 0) { throw 'Animation capture failed' }
    }

    $animation = Read-Capture $framesDir (-not $Opaque) 0
    $frameCount = [int]$animation.frames
    $expectedFrames = [math]::Max(1, [math]::Floor(([double]$animation.loop_seconds * $Fps) + 0.5))
    Assert-Near $frameCount $expectedFrames 'Animation loop frame count'
    if ($PosterTime -ge [double]$animation.loop_seconds) { throw 'PosterTime must be inside the scene animation loop.' }
    $posterIndex = [math]::Min($frameCount - 1, [int][math]::Floor($PosterTime * $Fps + 0.5))
    # Capture the opaque cover at exactly the same sampled pose as the poster.
    $sampleTime = $posterIndex / [double]$Fps
    $timeArgument = $sampleTime.ToString([Globalization.CultureInfo]::InvariantCulture)
    if (-not $SkipRender) {
        & $capture --scene $Scene --size $Size --frames 1 --fps $Fps --time $timeArgument `
            --opaque --preset $Preset --warmup $Warmup --output $coverDir
        if ($LASTEXITCODE -ne 0) { throw 'Opaque cover capture failed' }
    }
    $coverManifest = Read-Capture $coverDir $false $sampleTime
    Assert-Near $coverManifest.frames 1 'Cover frame count'
    Assert-Near $coverManifest.loop_seconds ([double]$animation.loop_seconds) 'Cover loop duration'
    if (($animation.source_inputs | ConvertTo-Json -Compress) -ne
        ($coverManifest.source_inputs | ConvertTo-Json -Compress)) {
        throw 'The animation and cover were captured from different sources; render again.'
    }

    # Validate both captures completely before replacing any public output.
    if ($Homepage) {
        $mediaDir = Join-Path $repoRoot 'docs/public/media'
        $imagesDir = Join-Path $repoRoot 'docs/public/images'
        New-Item -ItemType Directory -Force -Path $mediaDir, $imagesDir | Out-Null
        $webm = Join-Path $mediaDir 'demo.webm'
        $posterDst = Join-Path $imagesDir 'hero.png'
        $coverDst = Join-Path $imagesDir 'hero.jpg'
    } else {
        New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
        $webm = Join-Path $OutputDirectory 'loop.webm'
        $posterDst = Join-Path $OutputDirectory 'poster.png'
        $coverDst = Join-Path $OutputDirectory 'cover.jpg'
    }
    & $ffmpegPath -hide_banner -loglevel warning -y -framerate $Fps `
        -i (Join-Path $framesDir 'frame_%04d.png') -frames:v $frameCount `
        -c:v libvpx-vp9 -pix_fmt yuva420p -b:v 0 -crf 33 -deadline good -cpu-used 3 `
        -row-mt 1 -vf "scale=${OutputSize}:${OutputSize}:flags=lanczos" -an $webm
    if ($LASTEXITCODE -ne 0) { throw 'WebM encode failed' }

    $posterSrc = Join-Path $framesDir ('frame_{0:D4}.png' -f $posterIndex)
    & $ffmpegPath -hide_banner -loglevel warning -y -i $posterSrc `
        -vf "scale=${OutputSize}:${OutputSize}:flags=lanczos" -frames:v 1 -update 1 $posterDst
    if ($LASTEXITCODE -ne 0) { throw 'Poster encode failed' }
    & $ffmpegPath -hide_banner -loglevel warning -y -i (Join-Path $coverDir 'frame_0000.png') `
        -q:v 2 -frames:v 1 -update 1 $coverDst
    if ($LASTEXITCODE -ne 0) { throw 'Cover encode failed' }
    Write-Host ('{0}: {1} frames, {2}s. Outputs: {3}, {4}, {5}' -f `
        $Scene, $frameCount, ($frameCount / [double]$Fps), $webm, $posterDst, $coverDst)
}
finally { Pop-Location }
