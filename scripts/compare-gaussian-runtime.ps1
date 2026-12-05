#requires -Version 7.2

<#
.SYNOPSIS
    Runs a fail-closed Gaussian renderer performance comparison.

.DESCRIPTION
    This is a local, adapter-specific gate. It deliberately does not run in
    ordinary CI because the Gaussian corpus and a stable Vulkan GPU are external
    inputs. The runner reuses the headless `gaussian_splatting` probe and pins:

      * release + --locked + an explicit Cargo feature set;
      * Vulkan, one exact adapter, one asset content identity, and one camera;
      * warmup/trace/synchronization counts and Gaussian runtime policy;
      * alternating AB/BA process order.

    Revisions are exported with `git archive`; the working tree is never
    checked out. Prebuilt executables can be supplied instead. Every run must
    publish complete CPU/GPU traces, a non-empty workset, the expected camera
    and adapter, zero stream failures, and zero dropped GPU timing samples.
    Intentional workset capacity sampling is recorded and compared through the
    candidate/selected-splat workload identity instead of being rejected.
    TRACE load schemas v1/v2 keep `coarse_ready_ms`; v3 keeps
    `asset_ready_ms`. They are intentionally separate result columns.

    The default gate compares warm-orbit CPU median/p95, total GPU median/p95,
    Gaussian-pass GPU median/p95, and candidate/selected splats. JSON, raw
    CSV, logs, and a SHA-256 asset manifest are written below
    target/perf-results. Single-file PLY/SOG/MGS assets hash only that package;
    streamed directory assets hash the complete directory inventory.

.EXAMPLE
    pwsh scripts/compare-gaussian-runtime.ps1 -PlanOnly

.EXAMPLE
    pwsh scripts/compare-gaussian-runtime.ps1 `
      -AssetPath 'target/gaussian-benchmark/streamed-scene' `
      -CameraPath 'target/gaussian-benchmark/camera.json' `
      -ExpectedAdapterName 'Your Vulkan adapter name' `
      -BaselineRef 'your-baseline-ref' -CandidateRef HEAD -Blocks 4

    Use your streamed scene, camera file, exact Vulkan adapter name and baseline Git ref.

.EXAMPLE
    pwsh scripts/compare-gaussian-runtime.ps1 `
      -AssetPath 'target/gaussian-benchmark/streamed-scene/lod-meta.json' `
      -CameraPath 'target/gaussian-benchmark/camera.json' `
      -ExpectedAdapterName 'Your Vulkan adapter name' `
      -BaselineBinary 'target/gaussian-benchmark/baseline/gaussian_splatting.exe' `
      -CandidateBinary 'target/gaussian-benchmark/candidate/gaussian_splatting.exe'

    Use the corresponding executable paths for prebuilt probes on your platform.
#>

[CmdletBinding()]
param(
    [string]$AssetPath = '',
    [string]$CameraPath = '',
    [string]$ExpectedAssetIdentity = '',
    [string]$ExpectedAdapterName = '',

    [string]$BaselineRef = 'd87fd8ba',
    [string]$CandidateRef = 'HEAD',
    [string]$BaselineBinary = '',
    [string]$CandidateBinary = '',

    [ValidateRange(1, 100)]
    [int]$Blocks = 4,
    [ValidateRange(0, 1000000)]
    [int]$WarmupFrames = 120,
    [ValidateRange(1, 1000000)]
    [int]$TraceFrames = 600,
    [ValidateRange(0, 1000000)]
    [int]$GpuSyncFrames = 4,
    [ValidateRange(1, 86400)]
    [int]$ProbeTimeoutSeconds = 180,
    [ValidateRange(1, 86400)]
    [int]$ProcessTimeoutSeconds = 1200,

    [ValidateSet('performance', 'balanced', 'quality')]
    [string]$RuntimePreset = 'balanced',
    [ValidateSet('preserve-reference-density', 'fill-visible')]
    [string]$BudgetStrategy = 'fill-visible',
    [ValidateSet('orbit', 'fixed-near')]
    [string]$CameraMotion = 'orbit',

    [ValidateRange(0.0, 1000.0)]
    [double]$MaxCpuRegressionPercent = 10.0,
    [ValidateRange(0.0, 1000.0)]
    [double]$MaxCpuP95RegressionPercent = 15.0,
    [ValidateRange(0.0, 1000.0)]
    [double]$MaxGpuRegressionPercent = 10.0,
    [ValidateRange(0.0, 1000.0)]
    [double]$MaxGpuP95RegressionPercent = 15.0,
    [ValidateRange(0.0, 1000.0)]
    [double]$MaxGaussianGpuRegressionPercent = 10.0,
    [ValidateRange(0.0, 1000.0)]
    [double]$MaxGaussianGpuP95RegressionPercent = 15.0,
    [ValidateRange(0.0, 100.0)]
    [double]$MaxSelectedSplatDeltaPercent = 0.0,
    [ValidateRange(0.0, 100.0)]
    [double]$MaxCandidateSplatDeltaPercent = 2.0,

    [string]$Features = 'winit,advanced_noise,3dgs-npz,3dgs-sog,rdg_bench_support',
    [string]$OutputDirectory = '',
    [switch]$ParserSelfTest,
    [switch]$PlanOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$InvariantCulture = [Globalization.CultureInfo]::InvariantCulture
$ProbeRelativePath = 'examples/gaussian_splatting.rs'
$ProbeName = 'gaussian_splatting'
$TracePrefixes = @(
    'GAUSSIAN_PROBE_CAMERA',
    'GAUSSIAN_TRACE_LOAD',
    'GAUSSIAN_TRACE_PHASE',
    'GAUSSIAN_TRACE_GPU',
    'GAUSSIAN_TRACE_FINAL'
)
$ProbeEnvironmentNames = @(
    'MYTH_GAUSSIAN_PROBE',
    'MYTH_GAUSSIAN_LOAD_PROBE',
    'MYTH_GAUSSIAN_ASSET',
    'MYTH_GAUSSIAN_PACKAGE',
    'MYTH_GAUSSIAN_PROBE_WARMUP_FRAMES',
    'MYTH_GAUSSIAN_PROBE_TRACE_FRAMES',
    'MYTH_GAUSSIAN_PROBE_TIMEOUT_SECS',
    'MYTH_GAUSSIAN_PROBE_INSTANCES',
    'MYTH_GAUSSIAN_PROBE_GPU_SYNC_FRAMES',
    'MYTH_GAUSSIAN_PROBE_CAMERA_PATH',
    'MYTH_GAUSSIAN_PROBE_RUNTIME_PRESET',
    'MYTH_GAUSSIAN_PROBE_BUDGET_STRATEGY',
    'MYTH_GAUSSIAN_PROBE_CAMERA_MOTION',
    'MYTH_GAUSSIAN_PROBE_VISIBLE_STATS',
    'MYTH_GAUSSIAN_QUALITY_PROBE',
    'MYTH_GAUSSIAN_VOXEL',
    'MYTH_GAUSSIAN_WALK_SEED'
)

function Get-NativeCommandPath {
    param([Parameter(Mandatory)][string]$Name)
    $command = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($null -eq $command) {
        throw "Required command '$Name' was not found."
    }
    return $command.Source
}

function Resolve-FullPath {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$BasePath
    )
    if ([IO.Path]::IsPathFullyQualified($Path)) {
        return [IO.Path]::GetFullPath($Path)
    }
    return [IO.Path]::GetFullPath((Join-Path $BasePath $Path))
}

function Get-NormalizedComparisonPath {
    param([Parameter(Mandatory)][string]$Path)
    $fullPath = [IO.Path]::GetFullPath($Path)
    $pathRoot = [IO.Path]::GetPathRoot($fullPath)
    if (-not $fullPath.Equals($pathRoot, [StringComparison]::OrdinalIgnoreCase)) {
        $fullPath = $fullPath.TrimEnd(
            [IO.Path]::DirectorySeparatorChar,
            [IO.Path]::AltDirectorySeparatorChar
        )
    }
    return $fullPath
}

function Get-PathStringComparison {
    if ($IsWindows) {
        return [StringComparison]::OrdinalIgnoreCase
    }
    return [StringComparison]::Ordinal
}

function Test-PathEqual {
    param(
        [Parameter(Mandatory)][string]$Left,
        [Parameter(Mandatory)][string]$Right
    )
    return (Get-NormalizedComparisonPath $Left).Equals(
        (Get-NormalizedComparisonPath $Right),
        (Get-PathStringComparison)
    )
}

function Test-PathSameOrChild {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$Root
    )
    $fullPath = Get-NormalizedComparisonPath $Path
    $fullRoot = Get-NormalizedComparisonPath $Root
    if ($fullPath.Equals($fullRoot, (Get-PathStringComparison))) {
        return $true
    }
    $prefix = $fullRoot
    if (-not $prefix.EndsWith([IO.Path]::DirectorySeparatorChar) -and
        -not $prefix.EndsWith([IO.Path]::AltDirectorySeparatorChar)) {
        $prefix += [IO.Path]::DirectorySeparatorChar
    }
    return $fullPath.StartsWith($prefix, (Get-PathStringComparison))
}

function Assert-SafeChildPath {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$Root
    )
    if ((Test-PathEqual $Path $Root) -or -not (Test-PathSameOrChild $Path $Root)) {
        throw "Path must be a strict child of '$Root': $Path"
    }
}

function Test-FinitePositive {
    param([double]$Value)
    return [double]::IsFinite($Value) -and $Value -gt 0.0
}

function Test-FiniteNonNegative {
    param([double]$Value)
    return [double]::IsFinite($Value) -and $Value -ge 0.0
}

function Normalize-CargoFeatureList {
    param([Parameter(Mandatory)][string]$Value)
    $features = [Collections.Generic.SortedSet[string]]::new([StringComparer]::Ordinal)
    foreach ($item in ($Value -split ',')) {
        $feature = $item.Trim()
        if ([string]::IsNullOrWhiteSpace($feature) -or $feature -cnotmatch '^[A-Za-z0-9_-]+$') {
            throw "Invalid Cargo feature list '$Value'."
        }
        if (-not $features.Add($feature)) {
            throw "Cargo feature '$feature' was specified more than once."
        }
    }
    if ($features.Count -eq 0) {
        throw 'At least one Cargo feature is required.'
    }
    return [string]::Join(',', $features)
}

function Get-Sha256String {
    param([Parameter(Mandatory)][string]$Text)
    $bytes = [Text.Encoding]::UTF8.GetBytes($Text)
    $algorithm = [Security.Cryptography.SHA256]::Create()
    try {
        return [Convert]::ToHexString($algorithm.ComputeHash($bytes)).ToLowerInvariant()
    } finally {
        $algorithm.Dispose()
    }
}

function Get-FileSha256 {
    param([Parameter(Mandatory)][string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-SortedAssetInventory {
    param([Parameter(Mandatory)][string]$Root)
    $entries = [Collections.Generic.SortedDictionary[string, object]]::new(
        [StringComparer]::Ordinal
    )
    foreach ($file in @(Get-ChildItem -LiteralPath $Root -Recurse -File)) {
        $relative = [IO.Path]::GetRelativePath($Root, $file.FullName).Replace('\', '/')
        if ($entries.ContainsKey($relative)) {
            throw "Gaussian asset contains a duplicate relative path '$relative'."
        }
        $entries.Add($relative, $file)
    }
    return @($entries.GetEnumerator() | ForEach-Object {
        [pscustomobject]@{ RelativePath = $_.Key; File = $_.Value }
    })
}

function Convert-TraceLine {
    param(
        [Parameter(Mandatory)][string]$Line,
        [Parameter(Mandatory)][string]$Prefix
    )
    if (-not $Line.StartsWith("$Prefix ", [StringComparison]::Ordinal)) {
        throw "Expected a $Prefix line, got: $Line"
    }
    $payload = $Line.Substring($Prefix.Length + 1)
    $matches = [regex]::Matches(
        $payload,
        '(?<key>[A-Za-z0-9_]+)=(?<value>"(?:\\.|[^"\\])*"|[^\s]+)'
    )
    if ($matches.Count -eq 0) {
        throw "$Prefix did not contain key=value fields: $Line"
    }
    $fields = @{}
    $cursor = 0
    foreach ($match in $matches) {
        if ($match.Index -gt $cursor) {
            $gap = $payload.Substring($cursor, $match.Index - $cursor)
            if (-not [string]::IsNullOrWhiteSpace($gap)) {
                throw "Malformed $Prefix payload near '$gap': $Line"
            }
        }
        $key = $match.Groups['key'].Value
        if ($fields.ContainsKey($key)) {
            throw "$Prefix repeated field '$key': $Line"
        }
        $fields[$key] = $match.Groups['value'].Value
        $cursor = $match.Index + $match.Length
    }
    if ($cursor -lt $payload.Length) {
        $tail = $payload.Substring($cursor)
        if (-not [string]::IsNullOrWhiteSpace($tail)) {
            throw "Malformed $Prefix payload tail '$tail': $Line"
        }
    }
    if (-not $fields.ContainsKey('version')) {
        throw "$Prefix is missing version: $Line"
    }
    return [pscustomobject]@{
        Prefix = $Prefix
        Version = [int]::Parse($fields.version, $InvariantCulture)
        Fields = $fields
        Line = $Line
    }
}

function Get-TraceField {
    param(
        [Parameter(Mandatory)]$Trace,
        [Parameter(Mandatory)][string]$Name
    )
    if (-not $Trace.Fields.ContainsKey($Name)) {
        throw "$($Trace.Prefix) v$($Trace.Version) is missing '$Name': $($Trace.Line)"
    }
    return $Trace.Fields[$Name]
}

function Get-TraceInt64 {
    param([Parameter(Mandatory)]$Trace, [Parameter(Mandatory)][string]$Name)
    return [long]::Parse((Get-TraceField $Trace $Name), $InvariantCulture)
}

function Get-TraceDouble {
    param([Parameter(Mandatory)]$Trace, [Parameter(Mandatory)][string]$Name)
    return [double]::Parse((Get-TraceField $Trace $Name), $InvariantCulture)
}

function Get-OptionalTraceDouble {
    param([Parameter(Mandatory)]$Trace, [Parameter(Mandatory)][string]$Name)
    if (-not $Trace.Fields.ContainsKey($Name)) {
        return $null
    }
    return [double]::Parse($Trace.Fields[$Name], $InvariantCulture)
}

function Get-SingleTrace {
    param(
        [Parameter(Mandatory)]$Traces,
        [Parameter(Mandatory)][string]$Prefix,
        [string]$Name = ''
    )
    $matching = @($Traces | Where-Object {
        $_.Prefix -eq $Prefix -and (
            [string]::IsNullOrEmpty($Name) -or
            ($_.Fields.ContainsKey('name') -and $_.Fields.name -eq $Name)
        )
    })
    if ($matching.Count -ne 1) {
        $suffix = if ($Name) { " name=$Name" } else { '' }
        throw "Expected exactly one $Prefix$suffix line, found $($matching.Count)."
    }
    return $matching[0]
}

function Convert-ProbeOutput {
    param([Parameter(Mandatory)][string]$Output)
    $lines = @($Output -split '\r?\n')
    $traces = [Collections.Generic.List[object]]::new()
    foreach ($line in $lines) {
        foreach ($prefix in $TracePrefixes) {
            if ($line.StartsWith("$prefix ", [StringComparison]::Ordinal)) {
                $traces.Add((Convert-TraceLine $line $prefix))
                break
            }
        }
    }
    $adapterLines = @($lines | Where-Object {
        $_.StartsWith('GAUSSIAN_PROBE_ADAPTER ', [StringComparison]::Ordinal)
    })
    if ($adapterLines.Count -ne 1) {
        throw "Expected exactly one GAUSSIAN_PROBE_ADAPTER line, found $($adapterLines.Count)."
    }
    $adapterJson = $adapterLines[0].Substring('GAUSSIAN_PROBE_ADAPTER '.Length)
    try {
        $adapter = $adapterJson | ConvertFrom-Json -Depth 20
    } catch {
        throw "Malformed GAUSSIAN_PROBE_ADAPTER JSON: $adapterJson"
    }

    $camera = Get-SingleTrace $traces 'GAUSSIAN_PROBE_CAMERA'
    $load = Get-SingleTrace $traces 'GAUSSIAN_TRACE_LOAD'
    $cold = Get-SingleTrace $traces 'GAUSSIAN_TRACE_PHASE' 'cold'
    $warm = Get-SingleTrace $traces 'GAUSSIAN_TRACE_PHASE' 'warm'
    $coldGpu = Get-SingleTrace $traces 'GAUSSIAN_TRACE_GPU' 'cold'
    $warmGpu = Get-SingleTrace $traces 'GAUSSIAN_TRACE_GPU' 'warm'
    $final = Get-SingleTrace $traces 'GAUSSIAN_TRACE_FINAL'

    if ($camera.Version -ne 1) {
        throw "Unsupported GAUSSIAN_PROBE_CAMERA v$($camera.Version)."
    }
    if ($load.Version -notin @(1, 2, 3)) {
        throw "Unsupported GAUSSIAN_TRACE_LOAD v$($load.Version)."
    }
    if ($cold.Version -notin @(1, 2) -or $warm.Version -notin @(1, 2)) {
        throw 'Unsupported GAUSSIAN_TRACE_PHASE schema.'
    }
    if ($cold.Version -ne $warm.Version) {
        throw 'Cold and warm GAUSSIAN_TRACE_PHASE schemas do not match.'
    }
    if ($coldGpu.Version -notin @(1, 2) -or $warmGpu.Version -notin @(1, 2)) {
        throw 'Unsupported GAUSSIAN_TRACE_GPU schema.'
    }
    if ($coldGpu.Version -ne $warmGpu.Version) {
        throw 'Cold and warm GAUSSIAN_TRACE_GPU schemas do not match.'
    }
    if ($final.Version -notin @(1, 2)) {
        throw "Unsupported GAUSSIAN_TRACE_FINAL v$($final.Version)."
    }

    $coarseReadyMs = $null
    $assetReadyMs = $null
    if ($load.Version -in @(1, 2)) {
        $coarseReadyMs = Get-TraceDouble $load 'coarse_ready_ms'
        if ($load.Fields.ContainsKey('asset_ready_ms')) {
            throw 'TRACE LOAD v1/v2 must not alias asset_ready_ms to coarse_ready_ms.'
        }
    } else {
        $assetReadyMs = Get-TraceDouble $load 'asset_ready_ms'
        if ($load.Fields.ContainsKey('coarse_ready_ms')) {
            throw 'TRACE LOAD v3 must not alias coarse_ready_ms to asset_ready_ms.'
        }
    }

    return [pscustomobject]@{
        Adapter = $adapter
        Camera = $camera
        Load = $load
        Cold = $cold
        Warm = $warm
        ColdGpu = $coldGpu
        WarmGpu = $warmGpu
        Final = $final
        CoarseReadyMs = $coarseReadyMs
        AssetReadyMs = $assetReadyMs
    }
}

function Assert-ParserSelfTest {
    $singleFile = [IO.Path]::GetTempFileName()
    try {
        $singleIdentity = Get-AssetIdentity $singleFile
        if ($singleIdentity.InventoryMode -ne 'single-file' -or
            $singleIdentity.FileCount -ne 1 -or
            $singleIdentity.ManifestPath -cne [IO.Path]::GetFullPath($singleFile)) {
            throw 'Single-file Gaussian asset identity self-test failed.'
        }
        Assert-AssetInventoryUnchanged $singleIdentity
    } finally {
        Remove-Item -LiteralPath $singleFile -Force -ErrorAction SilentlyContinue
    }
    foreach ($fixture in @(
        'GAUSSIAN_TRACE_LOAD version=1 source="C:\\fixture\\Streamed Scene\\lod-meta.json" coarse_ready_ms=1.25 initial_settle_ms=2 splats=3 instances=1 scene_extent=4 camera_mode=fixed camera_target_x=0 camera_target_y=1 camera_target_z=2 camera_radius=3 warmup_frames=4 trace_frames=5 gpu_sync_frames=1',
        'GAUSSIAN_TRACE_LOAD version=2 source="C:\\fixture\\Streamed Scene\\lod-meta.json" runtime_preset=balanced strategy=preserve-reference-density coarse_ready_ms=1.25 initial_settle_ms=2 splats=3 instances=1 scene_extent=4 camera_mode=fixed camera_target_x=0 camera_target_y=1 camera_target_z=2 camera_radius=3 warmup_frames=4 trace_frames=5 gpu_sync_frames=1',
        'GAUSSIAN_TRACE_LOAD version=3 source="C:\\fixture\\Streamed Scene\\lod-meta.json" runtime_preset=balanced strategy=preserve-reference-density camera_motion=orbit asset_ready_ms=1.25 initial_settle_ms=2 splats=3 instances=1 scene_extent=4 camera_mode=fixed camera_target_x=0 camera_target_y=1 camera_target_z=2 camera_radius=3 warmup_frames=4 trace_frames=5 gpu_sync_frames=1'
    )) {
        $trace = Convert-TraceLine $fixture 'GAUSSIAN_TRACE_LOAD'
        if ((Get-TraceField $trace 'source') -notmatch 'Streamed Scene') {
            throw 'Quoted-path trace parser self-test failed.'
        }
    }
    $minimal = @'
GAUSSIAN_PROBE_CAMERA version=1 camera_mode=fixed camera_target_x=0 camera_target_y=1 camera_target_z=2 camera_radius=3
GAUSSIAN_PROBE_ADAPTER {"profile":"myth.wgpu-adapter-info.v1","name":"fixture","vendor":1,"device":2,"deviceType":"DiscreteGpu","driver":"fixture","driverInfo":"fixture","backend":"Vulkan"}
GAUSSIAN_TRACE_LOAD version=3 source="E:\\fixture\\lod-meta.json" runtime_preset=balanced strategy=preserve-reference-density camera_motion=orbit asset_ready_ms=1.25 initial_settle_ms=2 splats=3 instances=1 scene_extent=4 camera_mode=fixed camera_target_x=0 camera_target_y=1 camera_target_z=2 camera_radius=3 warmup_frames=4 trace_frames=5 gpu_sync_frames=1
GAUSSIAN_TRACE_PHASE version=2 name=cold camera_motion=orbit paced=false gpu_sync_frames=1 frames=5 wall_elapsed_ms=1 wall_fps=5 cpu_fps=5 median_ms=1 p95_ms=2 p99_ms=2 max_ms=2 stream_failed_peak=0 workset_samples=1 workset_selected_splats_peak=3 workset_dropped_frames=0
GAUSSIAN_TRACE_PHASE version=2 name=warm camera_motion=orbit paced=false gpu_sync_frames=1 frames=5 wall_elapsed_ms=1 wall_fps=5 cpu_fps=5 median_ms=1 p95_ms=2 p99_ms=2 max_ms=2 stream_failed_peak=0 workset_samples=1 workset_selected_splats_peak=3 workset_dropped_frames=0
GAUSSIAN_TRACE_GPU version=2 name=cold runtime_preset=balanced strategy=preserve-reference-density camera_motion=orbit serialized=true samples=5 first_renderer_frame=1 last_renderer_frame=5 contiguous=true frame_median_ms=1 frame_p95_ms=2 gaussian_median_ms=0.5 gaussian_p95_ms=1 gaussian_passes_min=1 gaussian_passes_max=1 dropped=0 errors=0
GAUSSIAN_TRACE_GPU version=2 name=warm runtime_preset=balanced strategy=preserve-reference-density camera_motion=orbit serialized=true samples=5 first_renderer_frame=6 last_renderer_frame=10 contiguous=true frame_median_ms=1 frame_p95_ms=2 gaussian_median_ms=0.5 gaussian_p95_ms=1 gaussian_passes_min=1 gaussian_passes_max=1 dropped=0 errors=0
GAUSSIAN_TRACE_FINAL version=2 camera_motion=orbit fine_settle_ms=1 colored_pixels=1 gaussian_changed_pixels=1 total_pixels=1 stream_failed_peak=0 stream_retries=0 gpu_over_budget_frames=0 workset_samples=1 workset_dropped_splats_peak=0 workset_dropped_frames=0
'@
    $parsed = Convert-ProbeOutput $minimal
    if ($parsed.Load.Version -ne 3 -or $parsed.AssetReadyMs -ne 1.25 -or $null -ne $parsed.CoarseReadyMs) {
        throw 'Complete TRACE v3 parser self-test failed.'
    }
    $v2Load = 'GAUSSIAN_TRACE_LOAD version=2 source="E:\\fixture\\lod-meta.json" runtime_preset=balanced strategy=fill-visible camera_motion=orbit coarse_ready_ms=1.5 initial_settle_ms=2 splats=3 instances=1 scene_extent=4 camera_mode=fixed camera_target_x=0 camera_target_y=1 camera_target_z=2 camera_radius=3 warmup_frames=4 trace_frames=5 gpu_sync_frames=1'
    $v2Output = [regex]::Replace($minimal, '(?m)^GAUSSIAN_TRACE_LOAD .+$', $v2Load)
    $parsedV2 = Convert-ProbeOutput $v2Output
    if ($parsedV2.Load.Version -ne 2 -or $parsedV2.CoarseReadyMs -ne 1.5 -or $null -ne $parsedV2.AssetReadyMs) {
        throw 'Complete TRACE v2 parser self-test failed.'
    }
    $v1Load = 'GAUSSIAN_TRACE_LOAD version=1 source="E:\\fixture\\lod-meta.json" coarse_ready_ms=1.75 initial_settle_ms=2 splats=3 instances=1 scene_extent=4 camera_mode=fixed camera_target_x=0 camera_target_y=1 camera_target_z=2 camera_radius=3 warmup_frames=4 trace_frames=5 gpu_sync_frames=1'
    $v1Output = [regex]::Replace($minimal, '(?m)^GAUSSIAN_TRACE_LOAD .+$', $v1Load).
        Replace('GAUSSIAN_TRACE_PHASE version=2', 'GAUSSIAN_TRACE_PHASE version=1').
        Replace('GAUSSIAN_TRACE_GPU version=2', 'GAUSSIAN_TRACE_GPU version=1').
        Replace('GAUSSIAN_TRACE_FINAL version=2', 'GAUSSIAN_TRACE_FINAL version=1')
    $parsedV1 = Convert-ProbeOutput $v1Output
    if ($parsedV1.Load.Version -ne 1 -or $parsedV1.CoarseReadyMs -ne 1.75 -or $null -ne $parsedV1.AssetReadyMs) {
        throw 'Complete TRACE v1 parser self-test failed.'
    }
    $legacyContract = Convert-TraceLine `
        'GAUSSIAN_TRACE_PHASE version=1 name=warm' `
        'GAUSSIAN_TRACE_PHASE'
    Assert-TraceRuntimeContract $legacyContract 'balanced' 'fill-visible' 'orbit'
    $legacyMismatchRejected = $false
    try {
        Assert-TraceRuntimeContract `
            $legacyContract `
            'balanced' `
            'preserve-reference-density' `
            'orbit'
    } catch {
        $legacyMismatchRejected = $true
    }
    if (-not $legacyMismatchRejected) {
        throw 'TRACE v1 runtime contract must reject unsupported policy requests.'
    }
    $earlyV2Contract = Convert-TraceLine `
        'GAUSSIAN_TRACE_PHASE version=2 name=warm runtime_preset=balanced strategy=fill-visible' `
        'GAUSSIAN_TRACE_PHASE'
    Assert-TraceRuntimeContract $earlyV2Contract 'balanced' 'fill-visible' 'orbit'
    $newSchemaOmissionRejected = $false
    try {
        $incompleteV3Contract = Convert-TraceLine `
            'GAUSSIAN_TRACE_LOAD version=3 runtime_preset=balanced strategy=fill-visible' `
            'GAUSSIAN_TRACE_LOAD'
        Assert-TraceRuntimeContract $incompleteV3Contract 'balanced' 'fill-visible' 'orbit'
    } catch {
        $newSchemaOmissionRejected = $true
    }
    if (-not $newSchemaOmissionRejected) {
        throw 'Current TRACE schemas must fail closed when a runtime contract field is missing.'
    }
    $gateRows = [Collections.Generic.List[object]]::new()
    foreach ($block in 1..$Blocks) {
        $pattern = if (($block % 2) -eq 1) { 'AB' } else { 'BA' }
        $roles = if ($pattern -eq 'AB') { @('baseline', 'candidate') } else { @('candidate', 'baseline') }
        for ($position = 0; $position -lt $roles.Count; $position++) {
            $gateRows.Add([pscustomobject]@{
                Block = $block
                Role = $roles[$position]
                Pattern = $pattern
                Position = $position + 1
                Splats = 1000
                WarmCandidateSplatsPeak = 120
                WarmSelectedSplatsPeak = 100
                WarmCpuMedianMs = 10.0
                WarmCpuP95Ms = 12.0
                WarmGpuFrameMedianMs = 8.0
                WarmGpuFrameP95Ms = 9.0
                WarmGaussianGpuMedianMs = 6.0
                WarmGaussianGpuP95Ms = 7.0
            })
        }
    }
    if ((Get-GateSummary $gateRows.ToArray()).Verdict -ne 'PASS') {
        throw 'AB/BA gate helper self-test failed.'
    }
}

function Get-CameraIdentity {
    param([Parameter(Mandatory)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Camera path does not identify a file: $Path"
    }
    $raw = Get-Content -LiteralPath $Path -Raw -Encoding utf8
    try {
        $document = $raw | ConvertFrom-Json -Depth 10
    } catch {
        throw "Camera path is not valid JSON: $Path"
    }
    $actualNames = @($document.PSObject.Properties.Name | Sort-Object)
    $expectedNames = @('kind', 'radius', 'schemaVersion', 'target') | Sort-Object
    if (@(Compare-Object $actualNames $expectedNames).Count -ne 0) {
        throw 'Camera JSON must contain exactly kind, schemaVersion, target, and radius.'
    }
    if ($document.kind -ne 'myth.gaussian-probe-camera-path' -or $document.schemaVersion -ne '0.1') {
        throw 'Camera JSON has an unsupported kind or schemaVersion.'
    }
    if (@($document.target).Count -ne 3) {
        throw 'Camera target must contain exactly three values.'
    }
    $target = @($document.target | ForEach-Object { [double]$_ })
    $radius = [double]$document.radius
    if ($target.Where({ -not [double]::IsFinite($_) }).Count -ne 0 -or
        -not [double]::IsFinite($radius) -or $radius -le 0.0) {
        throw 'Camera target/radius must be finite and radius must be positive.'
    }
    return [pscustomobject][ordered]@{
        Path = $Path
        Sha256 = Get-FileSha256 $Path
        Target = $target
        Radius = $radius
    }
}

function Get-AssetIdentity {
    param([Parameter(Mandatory)][string]$InputPath)
    $sourcePath = [IO.Path]::GetFullPath($InputPath)
    $inventoryMode = ''
    if (Test-Path -LiteralPath $sourcePath -PathType Container) {
        $root = $sourcePath
        $manifestPath = Join-Path $root 'lod-meta.json'
        $inventoryMode = 'recursive-directory'
        if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
            throw "A Gaussian asset directory must contain lod-meta.json: $sourcePath"
        }
    } elseif (Test-Path -LiteralPath $sourcePath -PathType Leaf) {
        $manifestPath = $sourcePath
        $root = [IO.Path]::GetDirectoryName($manifestPath)
        $inventoryMode = if ([IO.Path]::GetFileName($manifestPath).Equals(
            'lod-meta.json',
            [StringComparison]::OrdinalIgnoreCase
        )) {
            'recursive-directory'
        } else {
            'single-file'
        }
    } else {
        throw "Gaussian asset path does not exist: $sourcePath"
    }
    $files = if ($inventoryMode -eq 'recursive-directory') {
        @(Get-SortedAssetInventory $root)
    } else {
        $file = Get-Item -LiteralPath $manifestPath
        @([pscustomobject]@{
            RelativePath = $file.Name
            File = $file
        })
    }
    if ($files.Count -eq 0) {
        throw "Gaussian asset inventory contains no files: $sourcePath"
    }
    $entries = [Collections.Generic.List[object]]::new()
    $identityText = [Text.StringBuilder]::new()
    [long]$totalBytes = 0
    foreach ($inventoryEntry in $files) {
        $relative = $inventoryEntry.RelativePath
        $file = $inventoryEntry.File
        $hash = Get-FileSha256 $file.FullName
        $totalBytes += $file.Length
        $entries.Add([pscustomobject][ordered]@{
            Path = $relative
            Bytes = $file.Length
            LastWriteUtcTicks = $file.LastWriteTimeUtc.Ticks
            Sha256 = $hash
        })
        [void]$identityText.Append($relative).Append("`0").Append($file.Length).
            Append("`0").Append($hash).Append("`n")
    }
    return [pscustomobject][ordered]@{
        Kind = 'myth.gaussian-content-manifest.v1'
        SourcePath = $sourcePath
        InventoryMode = $inventoryMode
        Root = $root
        ManifestPath = $manifestPath
        ManifestSha256 = Get-FileSha256 $manifestPath
        IdentitySha256 = Get-Sha256String $identityText.ToString()
        FileCount = $entries.Count
        TotalBytes = $totalBytes
        Files = $entries.ToArray()
    }
}

function Assert-AssetInventoryUnchanged {
    param([Parameter(Mandatory)]$Identity)
    $files = if ($Identity.InventoryMode -eq 'recursive-directory') {
        @(Get-SortedAssetInventory $Identity.Root)
    } elseif ($Identity.InventoryMode -eq 'single-file') {
        if (-not (Test-Path -LiteralPath $Identity.ManifestPath -PathType Leaf)) {
            @()
        } else {
            $file = Get-Item -LiteralPath $Identity.ManifestPath
            @([pscustomobject]@{
                RelativePath = $file.Name
                File = $file
            })
        }
    } else {
        throw "Unsupported Gaussian asset inventory mode '$($Identity.InventoryMode)'."
    }
    if ($files.Count -ne $Identity.FileCount) {
        throw "Gaussian asset file count changed during the comparison."
    }
    for ($index = 0; $index -lt $files.Count; $index++) {
        $expected = $Identity.Files[$index]
        $relative = $files[$index].RelativePath
        $actual = $files[$index].File
        if ($relative -cne $expected.Path -or $actual.Length -ne $expected.Bytes -or
            $actual.LastWriteTimeUtc.Ticks -ne $expected.LastWriteUtcTicks) {
            throw "Gaussian asset changed during the comparison at '$relative'."
        }
    }
}

function Invoke-GitText {
    param([Parameter(Mandatory)][string[]]$Arguments)
    $output = & $script:GitPath -C $script:RepoRoot @Arguments 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "git $($Arguments -join ' ') failed:`n$($output -join [Environment]::NewLine)"
    }
    return @($output | ForEach-Object { $_.ToString() })
}

function Resolve-ProbeTarget {
    param(
        [Parameter(Mandatory)][ValidateSet('baseline', 'candidate')][string]$Role,
        [Parameter(Mandatory)][string]$Ref,
        [string]$Binary = ''
    )
    if (-not [string]::IsNullOrWhiteSpace($Binary)) {
        $path = Resolve-FullPath $Binary $script:RepoRoot
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "$Role binary does not identify a file: $path"
        }
        return [pscustomobject]@{
            Role = $Role
            Ref = 'prebuilt'
            Oid = ''
            ShortOid = 'prebuilt'
            SnapshotPath = $script:RepoRoot
            TargetPath = ''
            BinaryPath = $path
            BinarySha256 = Get-FileSha256 $path
            Mode = 'binary'
        }
    }
    if ([string]::IsNullOrWhiteSpace($Ref)) {
        throw "$Role requires either a revision or a binary."
    }
    $revisionOutput = Invoke-GitText @('rev-parse', '--verify', "$Ref^{commit}")
    $oid = $revisionOutput | Where-Object { $_ -match '^[0-9a-fA-F]{40}$' } | Select-Object -Last 1
    if ($null -eq $oid) {
        throw "Could not resolve '$Ref' to a commit."
    }
    $oid = $oid.ToLowerInvariant()
    & $script:GitPath -C $script:RepoRoot cat-file -e "${oid}:$ProbeRelativePath"
    if ($LASTEXITCODE -ne 0) {
        throw "Revision '$Ref' does not contain $ProbeRelativePath."
    }
    return [pscustomobject]@{
        Role = $Role
        Ref = $Ref
        Oid = $oid
        ShortOid = $oid.Substring(0, 12)
        SnapshotPath = ''
        TargetPath = ''
        BinaryPath = ''
        BinarySha256 = ''
        Mode = 'revision'
    }
}

function New-SourceSnapshot {
    param([Parameter(Mandatory)]$Target)
    if ($Target.Mode -ne 'revision') { return }
    $snapshotPath = Join-Path $script:SnapshotRoot $Target.Oid
    $markerPath = Join-Path $snapshotPath '.perf-revision'
    Assert-SafeChildPath $snapshotPath $script:SnapshotRoot
    if (Test-Path -LiteralPath $snapshotPath) {
        if (-not (Test-Path -LiteralPath $markerPath -PathType Leaf) -or
            (Get-Content -LiteralPath $markerPath -Raw).Trim() -ne $Target.Oid) {
            throw "Incomplete or foreign snapshot exists at $snapshotPath; remove that exact directory before retrying."
        }
        $Target.SnapshotPath = $snapshotPath
        return
    }
    $nonce = [Guid]::NewGuid().ToString('N')
    $stagingPath = Join-Path $script:SnapshotRoot ".staging-$($Target.ShortOid)-$PID-$nonce"
    $stagingMarkerPath = Join-Path $stagingPath '.perf-revision'
    $archivePath = Join-Path $script:ResultsRoot ".$($Target.Role)-$($Target.ShortOid)-$nonce.tar"
    Assert-SafeChildPath $stagingPath $script:SnapshotRoot
    Assert-SafeChildPath $archivePath $script:ResultsRoot
    New-Item -ItemType Directory -Path $stagingPath | Out-Null
    try {
        & $script:GitPath -C $script:RepoRoot archive --format=tar --output=$archivePath $Target.Oid
        if ($LASTEXITCODE -ne 0) { throw "git archive failed for $($Target.Ref)." }
        & $script:TarPath -xf $archivePath -C $stagingPath
        if ($LASTEXITCODE -ne 0) { throw "tar extraction failed for $($Target.Ref)." }
        Set-Content -LiteralPath $stagingMarkerPath -Value $Target.Oid -NoNewline -Encoding utf8
        try {
            [IO.Directory]::Move($stagingPath, $snapshotPath)
        } catch {
            if (-not (Test-Path -LiteralPath $markerPath -PathType Leaf) -or
                (Get-Content -LiteralPath $markerPath -Raw).Trim() -ne $Target.Oid) {
                throw
            }
        }
    } finally {
        if (Test-Path -LiteralPath $archivePath) {
            Remove-Item -LiteralPath $archivePath -Force
        }
        if (Test-Path -LiteralPath $stagingPath) {
            Assert-SafeChildPath $stagingPath $script:SnapshotRoot
            Remove-Item -LiteralPath $stagingPath -Recurse -Force
        }
    }
    $Target.SnapshotPath = $snapshotPath
}

function Build-ProbeTarget {
    param([Parameter(Mandatory)]$Target)
    if ($Target.Mode -ne 'revision') { return }
    $targetPath = Join-Path $script:BuildRoot "$($Target.Oid)-$($script:BuildConfigurationIdentity.Substring(0, 16))"
    Assert-SafeChildPath $targetPath $script:BuildRoot
    New-Item -ItemType Directory -Path $targetPath -Force | Out-Null
    $Target.TargetPath = $targetPath
    $buildLog = Join-Path $script:ResultsRoot "build-$($Target.Role)-$($Target.ShortOid).log"
    Write-Host "Building $($Target.Role) $($Target.ShortOid) (release/locked)..."
    $previousTarget = [Environment]::GetEnvironmentVariable('CARGO_TARGET_DIR', 'Process')
    $previousIncremental = [Environment]::GetEnvironmentVariable('CARGO_INCREMENTAL', 'Process')
    try {
        $env:CARGO_TARGET_DIR = $targetPath
        $env:CARGO_INCREMENTAL = '0'
        & $script:CargoPath build `
            --manifest-path (Join-Path $Target.SnapshotPath 'Cargo.toml') `
            --release --locked --no-default-features --features $Features `
            --example $ProbeName 2>&1 | Tee-Object -FilePath $buildLog
        if ($LASTEXITCODE -ne 0) {
            throw "$($Target.Role) build failed; see $buildLog"
        }
    } finally {
        [Environment]::SetEnvironmentVariable('CARGO_TARGET_DIR', $previousTarget, 'Process')
        [Environment]::SetEnvironmentVariable('CARGO_INCREMENTAL', $previousIncremental, 'Process')
    }
    $extension = if ($IsWindows) { '.exe' } else { '' }
    $binaryPath = Join-Path $targetPath "release/examples/$ProbeName$extension"
    if (-not (Test-Path -LiteralPath $binaryPath -PathType Leaf)) {
        throw "Expected probe binary was not produced: $binaryPath"
    }
    $Target.BinaryPath = $binaryPath
    $Target.BinarySha256 = Get-FileSha256 $binaryPath
}

function Set-ProcessEnvironmentValue {
    param(
        [Parameter(Mandatory)]$StartInfo,
        [Parameter(Mandatory)][string]$Name,
        [AllowEmptyString()][string]$Value = ''
    )
    if ([string]::IsNullOrEmpty($Value)) {
        $StartInfo.Environment.Remove($Name) | Out-Null
    } else {
        $StartInfo.Environment[$Name] = $Value
    }
}

function Assert-Near {
    param(
        [Parameter(Mandatory)][double]$Actual,
        [Parameter(Mandatory)][double]$Expected,
        [Parameter(Mandatory)][string]$Label
    )
    if (-not [double]::IsFinite($Actual) -or -not [double]::IsFinite($Expected)) {
        throw "$Label must be finite."
    }
    $tolerance = [Math]::Max(1e-5, [Math]::Abs($Expected) * 1e-5)
    if ([Math]::Abs($Actual - $Expected) -gt $tolerance) {
        throw "$Label drifted: expected $Expected, observed $Actual."
    }
}

function Assert-TraceRuntimeContract {
    param(
        [Parameter(Mandatory)]$Trace,
        [Parameter(Mandatory)][string]$ExpectedRuntimePreset,
        [Parameter(Mandatory)][string]$ExpectedBudgetStrategy,
        [Parameter(Mandatory)][string]$ExpectedCameraMotion
    )
    $contracts = @(
        [pscustomobject]@{
            Field = 'runtime_preset'
            Expected = $ExpectedRuntimePreset
            LegacyMaximumVersion = 1
            LegacyValue = 'balanced'
        },
        [pscustomobject]@{
            Field = 'strategy'
            Expected = $ExpectedBudgetStrategy
            LegacyMaximumVersion = 1
            LegacyValue = 'fill-visible'
        },
        [pscustomobject]@{
            Field = 'camera_motion'
            Expected = $ExpectedCameraMotion
            LegacyMaximumVersion = 2
            LegacyValue = 'orbit'
        }
    )
    foreach ($contract in $contracts) {
        if ($Trace.Fields.ContainsKey($contract.Field)) {
            $actual = $Trace.Fields[$contract.Field]
            if ($actual -cne $contract.Expected) {
                throw "$($Trace.Prefix) used $($contract.Field) '$actual', expected '$($contract.Expected)'."
            }
            continue
        }
        if ($Trace.Version -le $contract.LegacyMaximumVersion -and
            $contract.Expected -ceq $contract.LegacyValue) {
            continue
        }
        throw "$($Trace.Prefix) v$($Trace.Version) does not report $($contract.Field); " +
            "its only accepted legacy value is '$($contract.LegacyValue)', but '$($contract.Expected)' was requested."
    }
}

function Assert-TraceIntegrity {
    param(
        [Parameter(Mandatory)]$Parsed,
        [Parameter(Mandatory)]$CameraIdentity,
        [Parameter(Mandatory)][string]$ExpectedSource
    )
    $sourceLiteral = Get-TraceField $Parsed.Load 'source'
    try { $source = $sourceLiteral | ConvertFrom-Json } catch { throw "TRACE source is not a JSON string: $sourceLiteral" }
    $resolvedSource = Resolve-FullPath $source $script:RepoRoot
    if (-not (Test-PathEqual $resolvedSource $ExpectedSource)) {
        throw "Probe loaded '$resolvedSource', expected '$ExpectedSource'."
    }
    if ((Get-TraceField $Parsed.Load 'camera_mode') -ne 'fixed') {
        throw 'Probe did not use the pinned camera path.'
    }
    foreach ($trace in @($Parsed.Load, $Parsed.Cold, $Parsed.Warm, $Parsed.ColdGpu, $Parsed.WarmGpu, $Parsed.Final)) {
        Assert-TraceRuntimeContract $trace $RuntimePreset $BudgetStrategy $CameraMotion
    }
    $sourceSplats = Get-TraceInt64 $Parsed.Load 'splats'
    if ((Get-TraceInt64 $Parsed.Load 'instances') -ne 1 -or
        (Get-TraceInt64 $Parsed.Load 'warmup_frames') -ne $WarmupFrames -or
        (Get-TraceInt64 $Parsed.Load 'trace_frames') -ne $TraceFrames -or
        (Get-TraceInt64 $Parsed.Load 'gpu_sync_frames') -ne $GpuSyncFrames -or
        $sourceSplats -le 0) {
        throw 'Probe load configuration/identity fields do not match the requested run.'
    }
    $readyMs = if ($null -ne $Parsed.AssetReadyMs) { $Parsed.AssetReadyMs } else { $Parsed.CoarseReadyMs }
    if (-not (Test-FiniteNonNegative $readyMs) -or
        -not (Test-FiniteNonNegative (Get-TraceDouble $Parsed.Load 'initial_settle_ms')) -or
        -not (Test-FiniteNonNegative (Get-TraceDouble $Parsed.Final 'fine_settle_ms'))) {
        throw 'Probe load/settle timings must be finite and non-negative.'
    }
    Assert-Near (Get-TraceDouble $Parsed.Camera 'camera_target_x') $CameraIdentity.Target[0] 'camera target X'
    Assert-Near (Get-TraceDouble $Parsed.Camera 'camera_target_y') $CameraIdentity.Target[1] 'camera target Y'
    Assert-Near (Get-TraceDouble $Parsed.Camera 'camera_target_z') $CameraIdentity.Target[2] 'camera target Z'
    Assert-Near (Get-TraceDouble $Parsed.Camera 'camera_radius') $CameraIdentity.Radius 'camera radius'

    foreach ($phase in @($Parsed.Cold, $Parsed.Warm)) {
        $selectedSplats = Get-TraceInt64 $phase 'workset_selected_splats_peak'
        $candidateSplats = Get-TraceInt64 $phase 'workset_candidate_splats_peak'
        if ((Get-TraceInt64 $phase 'frames') -ne $TraceFrames -or
            (Get-TraceInt64 $phase 'workset_samples') -le 0 -or
            $selectedSplats -le 0 -or $candidateSplats -lt $selectedSplats -or
            (Get-TraceInt64 $phase 'stream_failed_peak') -ne 0) {
            throw "Incomplete/non-comparable $($phase.Fields.name) CPU trace."
        }
        foreach ($field in @('median_ms', 'p95_ms', 'p99_ms', 'max_ms', 'cpu_fps')) {
            if (-not (Test-FinitePositive (Get-TraceDouble $phase $field))) {
                throw "$($phase.Fields.name) CPU trace field '$field' must be finite and positive."
            }
        }
        if ($phase.Fields.ContainsKey('rdg_samples')) {
            if ((Get-TraceInt64 $phase 'rdg_samples') -ne $TraceFrames) {
                throw "$($phase.Fields.name) RDG trace does not cover every measured frame."
            }
            foreach ($field in @(
                'rdg_extract_median_ms',
                'rdg_prepare_median_ms',
                'rdg_finalize_median_ms',
                'rdg_record_median_ms',
                'rdg_submit_median_ms'
            )) {
                if (-not (Test-FiniteNonNegative (Get-TraceDouble $phase $field))) {
                    throw "$($phase.Fields.name) RDG trace field '$field' must be finite and non-negative."
                }
            }
        }
    }
    foreach ($gpu in @($Parsed.ColdGpu, $Parsed.WarmGpu)) {
        $samples = Get-TraceInt64 $gpu 'samples'
        $firstFrame = Get-TraceInt64 $gpu 'first_renderer_frame'
        $lastFrame = Get-TraceInt64 $gpu 'last_renderer_frame'
        $minimumPasses = Get-TraceInt64 $gpu 'gaussian_passes_min'
        $maximumPasses = Get-TraceInt64 $gpu 'gaussian_passes_max'
        if ($samples -ne $TraceFrames -or
            (Get-TraceInt64 $gpu 'dropped') -ne 0 -or
            (Get-TraceInt64 $gpu 'errors') -ne 0 -or
            $minimumPasses -le 0 -or $maximumPasses -lt $minimumPasses -or
            $firstFrame -lt 0 -or $lastFrame -lt $firstFrame -or
            ($lastFrame - $firstFrame + 1) -ne $samples -or
            (Get-TraceField $gpu 'contiguous') -ne 'true' -or
            (Get-TraceField $gpu 'serialized') -ne 'true') {
            throw "Incomplete/non-comparable $($gpu.Fields.name) GPU trace."
        }
        foreach ($field in @('frame_median_ms', 'frame_p95_ms', 'gaussian_median_ms', 'gaussian_p95_ms')) {
            if (-not (Test-FinitePositive (Get-TraceDouble $gpu $field))) {
                throw "$($gpu.Fields.name) GPU trace field '$field' must be finite and positive."
            }
        }
    }
    if ((Get-TraceInt64 $Parsed.Final 'stream_failed_peak') -ne 0 -or
        (Get-TraceInt64 $Parsed.Final 'gaussian_changed_pixels') -le 0 -or
        (Get-TraceInt64 $Parsed.Final 'workset_samples') -le 0 -or
        (Get-TraceInt64 $Parsed.Final 'workset_dropped_splats_peak') -lt 0 -or
        (Get-TraceInt64 $Parsed.Final 'workset_dropped_frames') -lt 0) {
        throw 'Final trace reported a failed or invisible workset.'
    }
}

function Invoke-ProbeProcess {
    param(
        [Parameter(Mandatory)]$Target,
        [Parameter(Mandatory)][int]$RunIndex,
        [Parameter(Mandatory)][int]$Block,
        [Parameter(Mandatory)][int]$Position,
        [Parameter(Mandatory)][string]$Pattern,
        [Parameter(Mandatory)]$AssetIdentity,
        [Parameter(Mandatory)]$CameraIdentity
    )
    $stem = 'run-{0:D3}-block-{1:D2}-{2}-{3}' -f $RunIndex, $Block, $Position, $Target.Role
    $stdoutPath = Join-Path $script:LogRoot "$stem.stdout.log"
    $stderrPath = Join-Path $script:LogRoot "$stem.stderr.log"
    $startInfo = [Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $Target.BinaryPath
    $startInfo.WorkingDirectory = $Target.SnapshotPath
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    foreach ($name in $ProbeEnvironmentNames) {
        $startInfo.Environment.Remove($name) | Out-Null
    }
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE' '1'
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_ASSET' $AssetIdentity.ManifestPath
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE_CAMERA_PATH' $CameraIdentity.Path
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE_WARMUP_FRAMES' "$WarmupFrames"
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE_TRACE_FRAMES' "$TraceFrames"
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE_GPU_SYNC_FRAMES' "$GpuSyncFrames"
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE_TIMEOUT_SECS' "$ProbeTimeoutSeconds"
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE_INSTANCES' '1'
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE_RUNTIME_PRESET' $RuntimePreset
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE_BUDGET_STRATEGY' $BudgetStrategy
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE_CAMERA_MOTION' $CameraMotion
    Set-ProcessEnvironmentValue $startInfo 'MYTH_GAUSSIAN_PROBE_VISIBLE_STATS' '0'
    Set-ProcessEnvironmentValue $startInfo 'WGPU_BACKEND' 'vulkan'
    Set-ProcessEnvironmentValue $startInfo 'WGPU_ADAPTER_NAME' $ExpectedAdapterName
    Set-ProcessEnvironmentValue $startInfo 'WGPU_POWER_PREF' 'high'
    Set-ProcessEnvironmentValue $startInfo 'RUST_LOG' 'warn,wgpu_core=warn,wgpu_hal=warn'
    Set-ProcessEnvironmentValue $startInfo 'RUST_BACKTRACE' '1'

    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    $startedUtc = [DateTimeOffset]::UtcNow
    try {
        Write-Host "[$RunIndex/$($Blocks * 2)] block $Block $Pattern position $Position -> $($Target.Role)"
        if (-not $process.Start()) { throw "Failed to start $($Target.Role) probe." }
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $timedOut = -not $process.WaitForExit($ProcessTimeoutSeconds * 1000)
        $exited = -not $timedOut
        if ($timedOut) {
            try { $process.Kill($true) } catch { Write-Warning $_ }
            $exited = $process.WaitForExit(30000)
        }
        $streamsCompleted = [Threading.Tasks.Task]::WaitAll(
            [Threading.Tasks.Task[]]@($stdoutTask, $stderrTask),
            30000
        )
        $stdout = if ($stdoutTask.IsCompletedSuccessfully) {
            $stdoutTask.Result
        } else {
            "[stdout capture did not complete]$([Environment]::NewLine)"
        }
        $stderr = if ($stderrTask.IsCompletedSuccessfully) {
            $stderrTask.Result
        } else {
            "[stderr capture did not complete]$([Environment]::NewLine)"
        }
        Set-Content -LiteralPath $stdoutPath -Value $stdout -NoNewline -Encoding utf8
        Set-Content -LiteralPath $stderrPath -Value $stderr -NoNewline -Encoding utf8
        if ($timedOut) {
            $detail = if ($exited -and $streamsCompleted) { '' } else { ' (termination or stream capture was incomplete)' }
            throw "$($Target.Role) probe timed out after $ProcessTimeoutSeconds seconds$detail; see $stdoutPath and $stderrPath"
        }
        if (-not $streamsCompleted) {
            throw "$($Target.Role) probe stream capture did not finish; see $stdoutPath and $stderrPath"
        }
        if ($process.ExitCode -ne 0) {
            throw "$($Target.Role) probe exited with $($process.ExitCode); see $stdoutPath and $stderrPath"
        }
        $parsed = Convert-ProbeOutput ($stdout + [Environment]::NewLine + $stderr)
        Assert-TraceIntegrity $parsed $CameraIdentity $AssetIdentity.ManifestPath

        $adapter = $parsed.Adapter
        if ($adapter.profile -ne 'myth.wgpu-adapter-info.v1' -or $adapter.backend -ine 'Vulkan') {
            throw "Probe selected an unsupported adapter profile/backend: $($adapter | ConvertTo-Json -Compress)"
        }
        if (-not $adapter.name.Equals($ExpectedAdapterName, [StringComparison]::OrdinalIgnoreCase)) {
            throw "Probe selected adapter '$($adapter.name)', expected '$ExpectedAdapterName'."
        }
        $adapterIdentity = @(
            $adapter.backend, $adapter.name, $adapter.vendor, $adapter.device,
            $adapter.deviceType, $adapter.driver, $adapter.driverInfo
        ) -join '|'
        if ($null -eq $script:ReferenceAdapterIdentity) {
            $script:ReferenceAdapterIdentity = $adapterIdentity
            $script:ReferenceAdapter = $adapter
        } elseif ($adapterIdentity -cne $script:ReferenceAdapterIdentity) {
            throw "Adapter/driver identity drifted during the comparison."
        }

        return [pscustomobject][ordered]@{
            RunIndex = $RunIndex
            Block = $Block
            Pattern = $Pattern
            Position = $Position
            Role = $Target.Role
            TargetMode = $Target.Mode
            RevisionRef = $Target.Ref
            RevisionOid = $Target.Oid
            BinarySha256 = $Target.BinarySha256
            StartedUtc = $startedUtc.ToString('O', $InvariantCulture)
            AssetIdentity = $AssetIdentity.IdentitySha256
            CameraIdentity = $CameraIdentity.Sha256
            AdapterIdentity = Get-Sha256String $adapterIdentity
            LoadTraceVersion = $parsed.Load.Version
            PhaseTraceVersion = $parsed.Warm.Version
            GpuTraceVersion = $parsed.WarmGpu.Version
            FinalTraceVersion = $parsed.Final.Version
            CoarseReadyMs = $parsed.CoarseReadyMs
            AssetReadyMs = $parsed.AssetReadyMs
            InitialSettleMs = Get-TraceDouble $parsed.Load 'initial_settle_ms'
            FineSettleMs = Get-TraceDouble $parsed.Final 'fine_settle_ms'
            GpuOverBudgetFrames = Get-TraceInt64 $parsed.Final 'gpu_over_budget_frames'
            Splats = Get-TraceInt64 $parsed.Load 'splats'
            ColdCpuMedianMs = Get-TraceDouble $parsed.Cold 'median_ms'
            ColdCpuP95Ms = Get-TraceDouble $parsed.Cold 'p95_ms'
            WarmCpuMedianMs = Get-TraceDouble $parsed.Warm 'median_ms'
            WarmCpuP95Ms = Get-TraceDouble $parsed.Warm 'p95_ms'
            WarmCpuFps = Get-TraceDouble $parsed.Warm 'cpu_fps'
            ColdGpuFrameMedianMs = Get-TraceDouble $parsed.ColdGpu 'frame_median_ms'
            ColdGaussianGpuMedianMs = Get-TraceDouble $parsed.ColdGpu 'gaussian_median_ms'
            WarmGpuFrameMedianMs = Get-TraceDouble $parsed.WarmGpu 'frame_median_ms'
            WarmGpuFrameP95Ms = Get-TraceDouble $parsed.WarmGpu 'frame_p95_ms'
            WarmGaussianGpuMedianMs = Get-TraceDouble $parsed.WarmGpu 'gaussian_median_ms'
            WarmGaussianGpuP95Ms = Get-TraceDouble $parsed.WarmGpu 'gaussian_p95_ms'
            WarmRdgExtractMedianMs = Get-OptionalTraceDouble $parsed.Warm 'rdg_extract_median_ms'
            WarmRdgPrepareMedianMs = Get-OptionalTraceDouble $parsed.Warm 'rdg_prepare_median_ms'
            WarmRdgFinalizeMedianMs = Get-OptionalTraceDouble $parsed.Warm 'rdg_finalize_median_ms'
            WarmRdgRecordMedianMs = Get-OptionalTraceDouble $parsed.Warm 'rdg_record_median_ms'
            WarmRdgSubmitMedianMs = Get-OptionalTraceDouble $parsed.Warm 'rdg_submit_median_ms'
            WarmCandidateSplatsPeak = Get-TraceInt64 $parsed.Warm 'workset_candidate_splats_peak'
            WarmSelectedSplatsPeak = Get-TraceInt64 $parsed.Warm 'workset_selected_splats_peak'
            WarmDroppedSplatsPeak = Get-TraceInt64 $parsed.Warm 'workset_dropped_splats_peak'
            WarmDroppedFrames = Get-TraceInt64 $parsed.Warm 'workset_dropped_frames'
            WarmWorksetSamples = Get-TraceInt64 $parsed.Warm 'workset_samples'
            StdoutLog = $stdoutPath
            StderrLog = $stderrPath
        }
    } finally {
        $process.Dispose()
    }
}

function Get-GeometricMeanRatio {
    param([Parameter(Mandatory)][double[]]$Ratios)
    if ($Ratios.Count -eq 0 -or
        $Ratios.Where({ -not [double]::IsFinite($_) -or $_ -le 0.0 }).Count -ne 0) {
        throw 'Geometric mean requires finite, positive ratios.'
    }
    return [Math]::Exp((($Ratios | ForEach-Object { [Math]::Log($_) } | Measure-Object -Average).Average))
}

function Get-GateSummary {
    param([Parameter(Mandatory)]$Rows)
    $rowArray = @($Rows)
    if ($rowArray.Count -ne ($Blocks * 2)) {
        throw "Expected $($Blocks * 2) AB/BA rows, found $($rowArray.Count)."
    }
    $baselineSourceSplats = @($rowArray | Where-Object Role -eq 'baseline' | Select-Object -ExpandProperty Splats -Unique)
    $candidateSourceSplats = @($rowArray | Where-Object Role -eq 'candidate' | Select-Object -ExpandProperty Splats -Unique)
    if ($baselineSourceSplats.Count -ne 1 -or $candidateSourceSplats.Count -ne 1) {
        throw 'Logical source splats were not deterministic within each revision.'
    }
    if ($baselineSourceSplats[0] -le 0 -or $candidateSourceSplats[0] -le 0) {
        throw 'Logical source splat counts must be positive.'
    }
    $paired = [Collections.Generic.List[object]]::new()
    foreach ($block in 1..$Blocks) {
        $pattern = if (($block % 2) -eq 1) { 'AB' } else { 'BA' }
        $expectedRoles = if ($pattern -eq 'AB') { @('baseline', 'candidate') } else { @('candidate', 'baseline') }
        $blockRows = @($rowArray | Where-Object Block -eq $block)
        if ($blockRows.Count -ne 2) {
            throw "Block $block does not contain exactly two rows."
        }
        foreach ($position in 1..2) {
            $positionRows = @($blockRows | Where-Object Position -eq $position)
            if ($positionRows.Count -ne 1 -or $positionRows[0].Pattern -cne $pattern -or
                $positionRows[0].Role -cne $expectedRoles[$position - 1]) {
                throw "Block $block is not the expected $pattern order at position $position."
            }
            $row = $positionRows[0]
            foreach ($metric in @(
                'WarmCpuMedianMs',
                'WarmCpuP95Ms',
                'WarmGpuFrameMedianMs',
                'WarmGpuFrameP95Ms',
                'WarmGaussianGpuMedianMs',
                'WarmGaussianGpuP95Ms'
            )) {
                if (-not (Test-FinitePositive ([double]$row.$metric))) {
                    throw "Block $block $($row.Role) metric '$metric' must be finite and positive."
                }
            }
            if ($row.WarmSelectedSplatsPeak -le 0 -or $row.WarmCandidateSplatsPeak -le 0 -or
                $row.WarmCandidateSplatsPeak -lt $row.WarmSelectedSplatsPeak) {
                throw "Block $block $($row.Role) has an invalid workset."
            }
        }
        $baseline = @($blockRows | Where-Object Role -eq 'baseline')
        $candidate = @($blockRows | Where-Object Role -eq 'candidate')
        if ($baseline.Count -ne 1 -or $candidate.Count -ne 1) {
            throw "Block $block is not a complete AB/BA pair."
        }
        $paired.Add([pscustomobject][ordered]@{
            Block = $block
            Pattern = $pattern
            CpuRatio = $candidate[0].WarmCpuMedianMs / $baseline[0].WarmCpuMedianMs
            CpuP95Ratio = $candidate[0].WarmCpuP95Ms / $baseline[0].WarmCpuP95Ms
            GpuFrameRatio = $candidate[0].WarmGpuFrameMedianMs / $baseline[0].WarmGpuFrameMedianMs
            GpuFrameP95Ratio = $candidate[0].WarmGpuFrameP95Ms / $baseline[0].WarmGpuFrameP95Ms
            GaussianGpuRatio = $candidate[0].WarmGaussianGpuMedianMs / $baseline[0].WarmGaussianGpuMedianMs
            GaussianGpuP95Ratio = $candidate[0].WarmGaussianGpuP95Ms / $baseline[0].WarmGaussianGpuP95Ms
            SelectedSplatDeltaPercent = [Math]::Abs(
                $candidate[0].WarmSelectedSplatsPeak - $baseline[0].WarmSelectedSplatsPeak
            ) * 100.0 / $baseline[0].WarmSelectedSplatsPeak
            CandidateSplatDeltaPercent = [Math]::Abs(
                $candidate[0].WarmCandidateSplatsPeak - $baseline[0].WarmCandidateSplatsPeak
            ) * 100.0 / $baseline[0].WarmCandidateSplatsPeak
        })
    }
    $cpuRatio = Get-GeometricMeanRatio ([double[]]@($paired | Select-Object -ExpandProperty CpuRatio))
    $cpuP95Ratio = Get-GeometricMeanRatio ([double[]]@($paired | Select-Object -ExpandProperty CpuP95Ratio))
    $gpuRatio = Get-GeometricMeanRatio ([double[]]@($paired | Select-Object -ExpandProperty GpuFrameRatio))
    $gpuP95Ratio = Get-GeometricMeanRatio ([double[]]@($paired | Select-Object -ExpandProperty GpuFrameP95Ratio))
    $gaussianRatio = Get-GeometricMeanRatio ([double[]]@($paired | Select-Object -ExpandProperty GaussianGpuRatio))
    $gaussianP95Ratio = Get-GeometricMeanRatio ([double[]]@($paired | Select-Object -ExpandProperty GaussianGpuP95Ratio))
    $selectedDeltas = [double[]]@($paired | Select-Object -ExpandProperty SelectedSplatDeltaPercent)
    $selectedDeltaMaximum = ($selectedDeltas | Measure-Object -Maximum).Maximum
    $selectedDeltaMean = ($selectedDeltas | Measure-Object -Average).Average
    $candidateDeltas = [double[]]@($paired | Select-Object -ExpandProperty CandidateSplatDeltaPercent)
    $candidateDeltaMaximum = ($candidateDeltas | Measure-Object -Maximum).Maximum
    $candidateDeltaMean = ($candidateDeltas | Measure-Object -Average).Average
    $baselineSelectedSamples = [long[]]@($rowArray | Where-Object Role -eq 'baseline' | Select-Object -ExpandProperty WarmSelectedSplatsPeak)
    $candidateSelectedSamples = [long[]]@($rowArray | Where-Object Role -eq 'candidate' | Select-Object -ExpandProperty WarmSelectedSplatsPeak)
    $baselineCandidateSamples = [long[]]@($rowArray | Where-Object Role -eq 'baseline' | Select-Object -ExpandProperty WarmCandidateSplatsPeak)
    $candidateCandidateSamples = [long[]]@($rowArray | Where-Object Role -eq 'candidate' | Select-Object -ExpandProperty WarmCandidateSplatsPeak)
    $cpuRegression = ($cpuRatio - 1.0) * 100.0
    $cpuP95Regression = ($cpuP95Ratio - 1.0) * 100.0
    $gpuRegression = ($gpuRatio - 1.0) * 100.0
    $gpuP95Regression = ($gpuP95Ratio - 1.0) * 100.0
    $gaussianRegression = ($gaussianRatio - 1.0) * 100.0
    $gaussianP95Regression = ($gaussianP95Ratio - 1.0) * 100.0
    $gateEpsilon = 1e-9
    $checks = [ordered]@{
        Cpu = [pscustomobject]@{
            Ratio = $cpuRatio
            RegressionPercent = $cpuRegression
            MaximumPercent = $MaxCpuRegressionPercent
            Passed = $cpuRegression -le ($MaxCpuRegressionPercent + $gateEpsilon)
        }
        CpuP95 = [pscustomobject]@{
            Ratio = $cpuP95Ratio
            RegressionPercent = $cpuP95Regression
            MaximumPercent = $MaxCpuP95RegressionPercent
            Passed = $cpuP95Regression -le ($MaxCpuP95RegressionPercent + $gateEpsilon)
        }
        GpuFrame = [pscustomobject]@{
            Ratio = $gpuRatio
            RegressionPercent = $gpuRegression
            MaximumPercent = $MaxGpuRegressionPercent
            Passed = $gpuRegression -le ($MaxGpuRegressionPercent + $gateEpsilon)
        }
        GpuFrameP95 = [pscustomobject]@{
            Ratio = $gpuP95Ratio
            RegressionPercent = $gpuP95Regression
            MaximumPercent = $MaxGpuP95RegressionPercent
            Passed = $gpuP95Regression -le ($MaxGpuP95RegressionPercent + $gateEpsilon)
        }
        GaussianGpu = [pscustomobject]@{
            Ratio = $gaussianRatio
            RegressionPercent = $gaussianRegression
            MaximumPercent = $MaxGaussianGpuRegressionPercent
            Passed = $gaussianRegression -le ($MaxGaussianGpuRegressionPercent + $gateEpsilon)
        }
        GaussianGpuP95 = [pscustomobject]@{
            Ratio = $gaussianP95Ratio
            RegressionPercent = $gaussianP95Regression
            MaximumPercent = $MaxGaussianGpuP95RegressionPercent
            Passed = $gaussianP95Regression -le ($MaxGaussianGpuP95RegressionPercent + $gateEpsilon)
        }
        SelectedSplats = [pscustomobject]@{
            BaselineMinimum = ($baselineSelectedSamples | Measure-Object -Minimum).Minimum
            BaselineMaximum = ($baselineSelectedSamples | Measure-Object -Maximum).Maximum
            CandidateMinimum = ($candidateSelectedSamples | Measure-Object -Minimum).Minimum
            CandidateMaximum = ($candidateSelectedSamples | Measure-Object -Maximum).Maximum
            MeanPairedDeltaPercent = $selectedDeltaMean
            MaxPairedDeltaPercent = $selectedDeltaMaximum
            MaximumPercent = $MaxSelectedSplatDeltaPercent
            Passed = $selectedDeltaMaximum -le ($MaxSelectedSplatDeltaPercent + $gateEpsilon)
        }
        CandidateSplats = [pscustomobject]@{
            BaselineMinimum = ($baselineCandidateSamples | Measure-Object -Minimum).Minimum
            BaselineMaximum = ($baselineCandidateSamples | Measure-Object -Maximum).Maximum
            CandidateMinimum = ($candidateCandidateSamples | Measure-Object -Minimum).Minimum
            CandidateMaximum = ($candidateCandidateSamples | Measure-Object -Maximum).Maximum
            MeanPairedDeltaPercent = $candidateDeltaMean
            MaxPairedDeltaPercent = $candidateDeltaMaximum
            MaximumPercent = $MaxCandidateSplatDeltaPercent
            Passed = $candidateDeltaMaximum -le ($MaxCandidateSplatDeltaPercent + $gateEpsilon)
        }
        SourceSplats = [pscustomobject]@{
            Baseline = $baselineSourceSplats[0]
            Candidate = $candidateSourceSplats[0]
            Passed = $baselineSourceSplats[0] -eq $candidateSourceSplats[0]
        }
    }
    $passed = @($checks.Values | Where-Object { -not $_.Passed }).Count -eq 0
    return [pscustomobject][ordered]@{
        Verdict = if ($passed) { 'PASS' } else { 'FAIL' }
        Blocks = $Blocks
        Paired = $paired.ToArray()
        Checks = [pscustomobject]$checks
    }
}

Assert-ParserSelfTest
if ($ParserSelfTest) {
    Write-Host 'Gaussian trace parser self-test: PASS'
    return
}

$Features = Normalize-CargoFeatureList $Features
if ($ProcessTimeoutSeconds -le $ProbeTimeoutSeconds) {
    throw 'ProcessTimeoutSeconds must be greater than ProbeTimeoutSeconds.'
}
$BuildConfigurationIdentity = Get-Sha256String (
    "release|locked|no-default-features|$Features|example=$ProbeName"
)

$plan = [pscustomobject][ordered]@{
    Runner = 'myth.gaussian-runtime-perf.v1'
    Backend = 'vulkan'
    Baseline = if ($BaselineBinary) { $BaselineBinary } else { $BaselineRef }
    Candidate = if ($CandidateBinary) { $CandidateBinary } else { $CandidateRef }
    Blocks = $Blocks
    Order = 'odd blocks AB; even blocks BA'
    Build = 'cargo build --release --locked --no-default-features'
    Features = $Features
    WarmupFrames = $WarmupFrames
    TraceFrames = $TraceFrames
    GpuSyncFrames = $GpuSyncFrames
    ProbeTimeoutSeconds = $ProbeTimeoutSeconds
    ProcessTimeoutSeconds = $ProcessTimeoutSeconds
    BuildConfigurationIdentity = $BuildConfigurationIdentity
    RuntimePreset = $RuntimePreset
    BudgetStrategy = $BudgetStrategy
    CameraMotion = $CameraMotion
    MaxCpuRegressionPercent = $MaxCpuRegressionPercent
    MaxCpuP95RegressionPercent = $MaxCpuP95RegressionPercent
    MaxGpuRegressionPercent = $MaxGpuRegressionPercent
    MaxGpuP95RegressionPercent = $MaxGpuP95RegressionPercent
    MaxGaussianGpuRegressionPercent = $MaxGaussianGpuRegressionPercent
    MaxGaussianGpuP95RegressionPercent = $MaxGaussianGpuP95RegressionPercent
    MaxSelectedSplatDeltaPercent = $MaxSelectedSplatDeltaPercent
    MaxCandidateSplatDeltaPercent = $MaxCandidateSplatDeltaPercent
    AssetPath = $AssetPath
    CameraPath = $CameraPath
    ExpectedAdapterName = $ExpectedAdapterName
}
if ($PlanOnly) {
    $plan | ConvertTo-Json -Depth 10
    return
}

if ([string]::IsNullOrWhiteSpace($AssetPath) -or
    [string]::IsNullOrWhiteSpace($CameraPath) -or
    [string]::IsNullOrWhiteSpace($ExpectedAdapterName)) {
    throw 'AssetPath, CameraPath, and ExpectedAdapterName are required outside -PlanOnly.'
}

$GitPath = Get-NativeCommandPath git
$RepoRoot = (& $GitPath -C $PSScriptRoot rev-parse --show-toplevel).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Could not resolve the Myth repository root.' }
$AssetPath = Resolve-FullPath $AssetPath $RepoRoot
$CameraPath = Resolve-FullPath $CameraPath $RepoRoot
$timestamp = [DateTimeOffset]::UtcNow.ToString('yyyyMMdd-HHmmss', $InvariantCulture)
$ResultsRoot = if ($OutputDirectory) {
    Resolve-FullPath $OutputDirectory $RepoRoot
} else {
    Join-Path $RepoRoot "target/perf-results/gaussian-runtime-$timestamp"
}
$SnapshotRoot = Join-Path $RepoRoot 'target/perf-snapshots/gaussian-runtime'
$BuildRoot = Join-Path $RepoRoot 'target/perf-targets/gaussian-runtime'
$LogRoot = Join-Path $ResultsRoot 'logs'

Write-Host 'Hashing the complete Gaussian asset once...'
$assetIdentity = Get-AssetIdentity $AssetPath
if ($ExpectedAssetIdentity -and
    -not $assetIdentity.IdentitySha256.Equals($ExpectedAssetIdentity, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Gaussian asset identity mismatch: expected $ExpectedAssetIdentity, observed $($assetIdentity.IdentitySha256)."
}
$cameraIdentity = Get-CameraIdentity $CameraPath

if (Test-Path -LiteralPath $ResultsRoot) {
    throw "Performance evidence output already exists; choose a new directory: $ResultsRoot"
}
foreach ($protectedRoot in @($assetIdentity.Root, $SnapshotRoot, $BuildRoot)) {
    if ((Test-PathSameOrChild $ResultsRoot $protectedRoot) -or
        (Test-PathSameOrChild $protectedRoot $ResultsRoot)) {
        throw "Performance evidence output must not overlap protected path '$protectedRoot'."
    }
}
New-Item -ItemType Directory -Path $ResultsRoot | Out-Null
New-Item -ItemType Directory -Path $SnapshotRoot, $BuildRoot -Force | Out-Null
New-Item -ItemType Directory -Path $LogRoot | Out-Null
$RawCsvPath = Join-Path $ResultsRoot 'raw.csv'
$ReferenceAdapterIdentity = $null
$ReferenceAdapter = $null
$assetIdentity | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $ResultsRoot 'asset-manifest.json') -Encoding utf8

$baseline = Resolve-ProbeTarget baseline $BaselineRef $BaselineBinary
$candidate = Resolve-ProbeTarget candidate $CandidateRef $CandidateBinary
$revisionTargets = @(@($baseline, $candidate) | Where-Object Mode -eq 'revision')
if ($revisionTargets.Count -gt 0) {
    $CargoPath = Get-NativeCommandPath cargo
    $TarPath = Get-NativeCommandPath tar
}
foreach ($target in @($baseline, $candidate)) {
    New-SourceSnapshot $target
    Build-ProbeTarget $target
}

$hostIdentity = [pscustomobject][ordered]@{
    MachineName = [Environment]::MachineName
    OsDescription = [Runtime.InteropServices.RuntimeInformation]::OSDescription
    ProcessArchitecture = [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString()
    LogicalProcessorCount = [Environment]::ProcessorCount
}
$runManifest = [pscustomobject][ordered]@{
    Schema = 'myth.gaussian-runtime-perf.v1'
    StartedUtc = [DateTimeOffset]::UtcNow.ToString('O', $InvariantCulture)
    Plan = $plan
    Host = $hostIdentity
    Asset = [pscustomobject]@{
        ManifestPath = $assetIdentity.ManifestPath
        ManifestSha256 = $assetIdentity.ManifestSha256
        IdentitySha256 = $assetIdentity.IdentitySha256
        FileCount = $assetIdentity.FileCount
        TotalBytes = $assetIdentity.TotalBytes
    }
    Camera = $cameraIdentity
    Baseline = $baseline
    Candidate = $candidate
}
$runManifest | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $ResultsRoot 'run-manifest.json') -Encoding utf8

$rows = [Collections.Generic.List[object]]::new()
$runIndex = 0
foreach ($block in 1..$Blocks) {
    $pattern = if (($block % 2) -eq 1) { 'AB' } else { 'BA' }
    $order = if ($pattern -eq 'AB') { @($baseline, $candidate) } else { @($candidate, $baseline) }
    for ($position = 0; $position -lt $order.Count; $position++) {
        $runIndex++
        Assert-AssetInventoryUnchanged $assetIdentity
        if ((Get-FileSha256 $assetIdentity.ManifestPath) -cne $assetIdentity.ManifestSha256) {
            throw 'Gaussian asset entry file changed during the comparison.'
        }
        if ((Get-FileSha256 $cameraIdentity.Path) -cne $cameraIdentity.Sha256) {
            throw 'Pinned camera file changed during the comparison.'
        }
        if ((Get-FileSha256 $order[$position].BinaryPath) -cne $order[$position].BinarySha256) {
            throw "$($order[$position].Role) binary changed during the comparison."
        }
        $row = Invoke-ProbeProcess $order[$position] $runIndex $block ($position + 1) $pattern $assetIdentity $cameraIdentity
        $rows.Add($row)
        $rows.ToArray() | Export-Csv -LiteralPath $RawCsvPath -NoTypeInformation -Encoding utf8
    }
}
Assert-AssetInventoryUnchanged $assetIdentity
$finalAssetIdentity = Get-AssetIdentity $assetIdentity.SourcePath
if ($finalAssetIdentity.IdentitySha256 -cne $assetIdentity.IdentitySha256) {
    throw "Gaussian asset content identity changed during the comparison."
}
if ((Get-FileSha256 $cameraIdentity.Path) -cne $cameraIdentity.Sha256) {
    throw 'Pinned camera file changed during the comparison.'
}
$summary = Get-GateSummary $rows.ToArray()
$summaryDocument = [pscustomobject][ordered]@{
    Schema = 'myth.gaussian-runtime-perf-summary.v1'
    CompletedUtc = [DateTimeOffset]::UtcNow.ToString('O', $InvariantCulture)
    Verdict = $summary.Verdict
    AssetIdentity = $assetIdentity.IdentitySha256
    CameraIdentity = $cameraIdentity.Sha256
    Adapter = $ReferenceAdapter
    Gate = $summary
}
$summaryPath = Join-Path $ResultsRoot 'summary.json'
$summaryDocument | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $summaryPath -Encoding utf8
$summaryDocument | ConvertTo-Json -Depth 20
Write-Host "Gaussian performance evidence: $ResultsRoot"
if ($summary.Verdict -ne 'PASS') {
    exit 2
}
