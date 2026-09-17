#requires -Version 7.2

<#
.SYNOPSIS
    Captures diagnostic GPU/resource evidence for the render-view refactor.
.DESCRIPTION
    Exports fresh measurement-only snapshots of two immutable revisions and
    overlays the exact same procedural probe and timestamp helper on both.
    Builds offline, serially, into separate per-snapshot target directories.
    CargoBuildRoot optionally reuses role/revision-specific build directories;
    baseline and candidate never share the same Cargo freshness cache.
    Runs ABBA then BAAB, retaining every process result and log. This small,
    instrumented, headless experiment is NOT a formal noninferiority gate.
    Existing worktrees, snapshots, and result directories are never modified.
.EXAMPLE
    pwsh scripts/capture-render-view-workloads.ps1 -PlanOnly
.EXAMPLE
    pwsh scripts/capture-render-view-workloads.ps1 `
        -OutputDirectory target/render-view-workloads/final
#>
[CmdletBinding()]
param(
    [string]$BaselineRef = '556343e7d342e825da0876868214a94a2a40da31',
    [string]$CandidateRef = 'HEAD',
    [ValidateRange(1, 100000)]
    [int]$WarmupFrames = 120,
    [ValidateRange(2, 100000)]
    [int]$MeasureFrames = 60,
    [ValidateSet('dx12')]
    [string]$Backend = 'dx12',
    [string]$ExpectedAdapter = '',
    [string]$OutputDirectory = '',
    [string]$CargoBuildRoot = '',
    [string]$GitExecutable = 'git',
    [ValidateRange(1, 86400)]
    [int]$ProcessTimeoutSeconds = 3600,
    [switch]$DiagnosticImages,
    [switch]$PlanOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$probeRelativePath = 'examples/render_view_workload_probe.rs'
$helperRelativePath = 'examples/support/serialized_rdg_trace.rs'
$features = 'rdg_bench_support,3dgs,wgpu/counters'
$workloadNames = @('basic_rigid', 'hf_rigid', 'hf_taa_rigid', 'hf_taa_pose', 'hf_gaussian')
$diagnosticArguments = if ($DiagnosticImages) { @('--diagnostic-images') } else { @() }

function Get-ToolPath([string]$Name) {
    return (Get-Command $Name -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
}

function Read-NativeTool([string]$Executable, [string[]]$Arguments) {
    $lines = & $Executable @Arguments 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable failed with exit code ${LASTEXITCODE}: $($lines -join [Environment]::NewLine)"
    }
    return ($lines -join [Environment]::NewLine).Trim()
}

function Save-Manifest {
    $manifest | ConvertTo-Json -Depth 20 |
        Set-Content -LiteralPath (Join-Path $runDirectory 'manifest.json') -Encoding utf8
}

function Invoke-RecordedProcess([string]$Name, [string]$Executable, [string[]]$Arguments,
    [string]$WorkingDirectory, [hashtable]$EnvironmentOverrides = @{}) {
    $stdoutPath = Join-Path $runDirectory "$Name.stdout.log"
    $stderrPath = Join-Path $runDirectory "$Name.stderr.log"
    $record = [ordered]@{
        Name = $Name; Executable = $Executable; Arguments = $Arguments
        WorkingDirectory = $WorkingDirectory; EnvironmentOverrides = $EnvironmentOverrides
        StartedUtc = [DateTime]::UtcNow.ToString('O'); ElapsedSeconds = $null; ExitCode = $null
        Stdout = [IO.Path]::GetFileName($stdoutPath); Stderr = [IO.Path]::GetFileName($stderrPath)
    }
    $manifest.Commands.Add($record)
    Save-Manifest
    Write-Host "Running $Name; logs: $runDirectory"
    $startInfo = [Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $Executable
    $startInfo.WorkingDirectory = $WorkingDirectory
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    foreach ($argument in $Arguments) { $startInfo.ArgumentList.Add($argument) }
    foreach ($entry in $EnvironmentOverrides.GetEnumerator()) {
        if ($null -eq $entry.Value) { $null = $startInfo.Environment.Remove($entry.Key) }
        else { $startInfo.Environment[$entry.Key] = [string]$entry.Value }
    }
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    $stdout = [IO.FileStream]::new($stdoutPath, [IO.FileMode]::CreateNew,
        [IO.FileAccess]::Write, [IO.FileShare]::ReadWrite, 1)
    $stderr = [IO.FileStream]::new($stderrPath, [IO.FileMode]::CreateNew,
        [IO.FileAccess]::Write, [IO.FileShare]::ReadWrite, 1)
    $watch = [Diagnostics.Stopwatch]::StartNew()
    try {
        if (-not $process.Start()) { throw "Could not start $Name." }
        $stdoutCopy = $process.StandardOutput.BaseStream.CopyToAsync($stdout)
        $stderrCopy = $process.StandardError.BaseStream.CopyToAsync($stderr)
        if (-not $process.WaitForExit($ProcessTimeoutSeconds * 1000)) {
            $process.Kill($true)
            $process.WaitForExit()
            [Threading.Tasks.Task]::WaitAll(@($stdoutCopy, $stderrCopy))
            throw "$Name exceeded $ProcessTimeoutSeconds seconds; its process tree was stopped."
        }
        [Threading.Tasks.Task]::WaitAll(@($stdoutCopy, $stderrCopy))
        $record.ExitCode = $process.ExitCode
        if ($process.ExitCode -ne 0) {
            throw "$Name failed with exit code $($process.ExitCode). Inspect $stderrPath and $stdoutPath."
        }
    } finally {
        $watch.Stop()
        $record.ElapsedSeconds = $watch.Elapsed.TotalSeconds
        $stdout.Dispose()
        $stderr.Dispose()
        $process.Dispose()
        Save-Manifest
    }
}

function Write-SourceInventory([string]$SourceDirectory, [string]$Destination) {
    # Targets live outside the snapshot. Hash the complete input tree both
    # before and after measurement; even unintentional source edits invalidate it.
    $lines = @(Get-ChildItem -LiteralPath $SourceDirectory -Recurse -File |
        Sort-Object FullName | ForEach-Object {
            '{0}  {1}' -f (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash,
                [IO.Path]::GetRelativePath($SourceDirectory, $_.FullName).Replace('\', '/')
        })
    [IO.File]::WriteAllLines($Destination, $lines, [Text.UTF8Encoding]::new($false))
    return (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash
}

function Normalize-Backend([string]$Name) {
    return ($Name -replace '[^A-Za-z0-9]', '').ToLowerInvariant()
}

function Assert-Result($Result, [string]$Name) {
    if ($Result.schema_version -ne 1 -or $Result.status -cne 'ok' -or
        $Result.warmup_frames -ne $WarmupFrames -or $Result.measure_frames -ne $MeasureFrames -or
        $Result.width -ne 256 -or $Result.height -ne 256) {
        throw "$Name has invalid status, schema, frame counts or target dimensions."
    }
    $actualNames = @($Result.workloads | ForEach-Object { $_.name })
    if ($actualNames.Count -ne $workloadNames.Count -or
        ($actualNames -join ',') -cne ($workloadNames -join ',')) {
        throw "$Name must contain all five workloads exactly once in the declared order."
    }
    foreach ($workload in $Result.workloads) {
        $label = "$Name/$($workload.name)"
        if ($workload.status -cne 'ok' -or $workload.warmup_frames -ne $WarmupFrames -or
            $workload.measure_frames -ne $MeasureFrames) { throw "$label has invalid workload status/counts." }
        if ((Normalize-Backend $workload.adapter.backend) -cne (Normalize-Backend $Backend) -or
            [string]::IsNullOrWhiteSpace($workload.adapter.name)) { throw "$label used an unexpected backend/adapter." }
        if ($ExpectedAdapter -and $workload.adapter.name -cne $ExpectedAdapter) {
            throw "$label did not use requested adapter '$ExpectedAdapter'."
        }
        $identity = @($workload.adapter.name, $workload.adapter.backend,
            $workload.adapter.driver, $workload.adapter.driver_info) -join '|'
        if ($null -eq $script:adapterIdentity) { $script:adapterIdentity = $identity }
        elseif ($script:adapterIdentity -cne $identity) { throw "$label changed the GPU/driver identity during capture." }
        if ($workload.gpu.supported -ne $true -or $workload.gpu.dropped -ne 0 -or
            $workload.gpu.errors -ne 0 -or @($workload.gpu.samples).Count -ne $MeasureFrames -or
            @($workload.gpu.pass_names).Count -eq 0) { throw "$label has incomplete GPU timestamp evidence." }
        # These steady workloads must keep the post-warmup execution graph live.
        # Execution names already exclude folded/culled declarations, which do
        # not receive timestamps; do not compare against declared_passes here.
        $warmPassNames = @($workload.execution_pass_names | Sort-Object -CaseSensitive -Unique)
        $timedPassNames = @($workload.gpu.pass_names | Sort-Object -CaseSensitive -Unique)
        if ($timedPassNames.Count -ne @($workload.gpu.pass_names).Count -or
            ($timedPassNames -join "`0") -cne ($warmPassNames -join "`0")) {
            throw "$label timestamp columns do not match its warm live execution passes."
        }
        $previousFrame = -1L
        foreach ($sample in $workload.gpu.samples) {
            if ($sample.renderer_frame -le $previousFrame -or $sample.total_ns -le 0 -or
                @($sample.pass_ns).Count -ne @($workload.gpu.pass_names).Count -or
                @($sample.pass_present).Count -ne @($workload.gpu.pass_names).Count -or
                @($sample.pass_present | Where-Object { $_ -ne $true }).Count -ne 0) {
                throw "$label has invalid or incomplete per-pass samples."
            }
            $previousFrame = [long]$sample.renderer_frame
        }
        if (@($workload.frame_facts).Count -ne $MeasureFrames -or
            @($workload.frame_facts | Where-Object { $_.queue_submitted -ne $true }).Count -ne 0 -or
            @($workload.frame_facts | Where-Object { $_.live_passes -le 0 -or $_.executed_passes -le 0 }).Count -ne 0 -or
            @($workload.execution_pass_names).Count -eq 0 -or @($workload.resource_names).Count -eq 0 -or
            $null -eq $workload.cpu_retained -or $workload.pixels.colored_pixels -le 0) {
            throw "$label did not provide complete submitted-frame, graph, allocation and image evidence."
        }
        foreach ($phase in @('cold', 'warm')) {
            $snapshot = $workload."${phase}_gpu_allocations"
            if ($null -eq $snapshot -or $null -eq $snapshot.hal_counters -or
                $null -eq $snapshot.backend_allocator) {
                throw "$label/$phase GPU allocation accounting is unavailable; this capture cannot accept the memory metric."
            }
            $hal = $snapshot.hal_counters
            $allocator = $snapshot.backend_allocator
            if ($hal.buffers -le 0 -or $hal.textures -le 0 -or
                $hal.buffer_memory -le 0 -or $hal.texture_memory -le 0 -or
                $allocator.total_allocated_bytes -le 0 -or
                $allocator.total_reserved_bytes -lt $allocator.total_allocated_bytes -or
                @($allocator.allocations).Count -eq 0) {
                throw "$label/$phase has incomplete GPU allocation accounting; zero/unsupported counters are not accepted."
            }
        }
        for ($sampleIndex = 0; $sampleIndex -lt $MeasureFrames; $sampleIndex++) {
            if ($workload.gpu.samples[$sampleIndex].renderer_frame -ne $workload.frame_facts[$sampleIndex].renderer_frame) {
                throw "$label GPU timings and CPU frame facts describe different submissions."
            }
            if ($workload.frame_facts[$sampleIndex].live_passes -ne @($workload.execution_pass_names).Count -or
                $workload.frame_facts[$sampleIndex].executed_passes -ne @($workload.execution_pass_names).Count) {
                throw "$label changed its warm live execution pass count during measurement."
            }
        }
        if ($workload.name -cne 'hf_gaussian' -and
            @($workload.frame_facts | Where-Object { $_.live_cpu_draw_submissions -le 0 }).Count -ne 0) {
            throw "$label did not submit a real CPU scene draw in every measured frame."
        }
        if ($workload.name -ceq 'hf_taa_pose' -and
            ($workload.pixels.pose_changed_pixels -le 0 -or
                $workload.pixels.morph_changed_pixels -lt 32 -or
                $workload.pixels.skin_changed_pixels -lt 32)) {
            throw "$label did not independently demonstrate visible Morph and Skin deformation."
        }
        if ($workload.name -ceq 'hf_gaussian' -and
            ($workload.pixels.gaussian_changed_pixels -le 0 -or $null -eq $workload.gaussian -or
                $workload.gaussian.resident_source_bytes -le 0 -or $workload.gaussian.resident_units -le 0)) {
            throw "$label did not visibly render a resident Gaussian source."
        }
    }
}

function Get-Mean([double[]]$Values) {
    return [double](($Values | Measure-Object -Average).Average)
}

function Get-Median([double[]]$Values) {
    $sorted = @($Values | Sort-Object)
    $middle = [int][Math]::Floor($sorted.Count / 2)
    if ($sorted.Count % 2) { return [double]$sorted[$middle] }
    return ([double]$sorted[$middle - 1] + [double]$sorted[$middle]) / 2.0
}

function Save-Comparison {
    $summaries = foreach ($workloadName in $workloadNames) {
        $rows = @($measurements | Where-Object { $_.Workload -ceq $workloadName })
        $baseline = @($rows | Where-Object Role -CEQ 'baseline')
        $candidate = @($rows | Where-Object Role -CEQ 'candidate')
        $paired = foreach ($block in 1..2) {
            $a = Get-Mean @($baseline | Where-Object Block -EQ $block | ForEach-Object GpuMeanNs)
            $b = Get-Mean @($candidate | Where-Object Block -EQ $block | ForEach-Object GpuMeanNs)
            [ordered]@{ Block = $block; BaselineMeanNs = $a; CandidateMeanNs = $b; ChangePercent = ($b / $a - 1.0) * 100.0 }
        }
        $baselineMean = Get-Mean @($baseline | ForEach-Object GpuMeanNs)
        $candidateMean = Get-Mean @($candidate | ForEach-Object GpuMeanNs)
        [ordered]@{
            Workload = $workloadName; ProcessesPerRevision = 4
            BaselineGpuMeanNs = $baselineMean; CandidateGpuMeanNs = $candidateMean
            GpuMeanChangePercent = ($candidateMean / $baselineMean - 1.0) * 100.0
            BaselineProcessMeansMedianNs = Get-Median @($baseline | ForEach-Object GpuMeanNs)
            CandidateProcessMeansMedianNs = Get-Median @($candidate | ForEach-Object GpuMeanNs)
            PairedBlocks = @($paired)
        }
    }
    [ordered]@{
        SchemaVersion = 1; Classification = 'diagnostic-only'; FormalNoninferiority = $false
        Scope = 'Procedural 256x256 headless workloads with serialized GPU timestamps and instrumentation; not production throughput.'
        AdapterIdentity = $script:adapterIdentity; Workloads = @($summaries)
        RawMetrics = 'process-metrics.json'; RawFiles = @($manifest.Results)
    } | ConvertTo-Json -Depth 20 |
        Set-Content -LiteralPath (Join-Path $runDirectory 'comparison-summary.json') -Encoding utf8
}

$gitPath = Get-ToolPath $GitExecutable
$cargoPath = Get-ToolPath 'cargo'
$rustcPath = Get-ToolPath 'rustc'
$tarPath = Get-ToolPath 'tar'
$overlays = foreach ($relativePath in @($probeRelativePath, $helperRelativePath)) {
    $path = Join-Path $repoRoot $relativePath
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing common measurement source: $path" }
    [ordered]@{ RelativePath = $relativePath; SourcePath = $path; Sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash }
}
$revisions = foreach ($role in @('baseline', 'candidate')) {
    $ref = if ($role -ceq 'baseline') { $BaselineRef } else { $CandidateRef }
    $oid = Read-NativeTool $gitPath @('-C', $repoRoot, 'rev-parse', '--verify', "$ref^{commit}")
    [ordered]@{ Role = $role; Ref = $ref; Revision = $oid; ArchiveSha256 = $null
        SnapshotPath = $null; TargetPath = $null; SourceInventorySha256 = $null
        CargoManifestSha256 = $null; CargoLockSha256 = $null; BinaryPath = $null; BinarySha256 = $null }
}
$runDirectory = if ($OutputDirectory) {
    if ([IO.Path]::IsPathRooted($OutputDirectory)) { [IO.Path]::GetFullPath($OutputDirectory) }
    else { [IO.Path]::GetFullPath((Join-Path $repoRoot $OutputDirectory)) }
} else {
    Join-Path $repoRoot ('target/render-view-workloads/{0}-{1}' -f
        [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'), [Guid]::NewGuid().ToString('N').Substring(0, 8))
}
foreach ($revision in $revisions) {
    $revision.SnapshotPath = Join-Path $runDirectory "sources/$($revision.Role)"
    $revision.TargetPath = if ($CargoBuildRoot) {
        $buildRoot = if ([IO.Path]::IsPathRooted($CargoBuildRoot)) {
            [IO.Path]::GetFullPath($CargoBuildRoot)
        } else {
            [IO.Path]::GetFullPath((Join-Path $repoRoot $CargoBuildRoot))
        }
        Join-Path $buildRoot ('{0}-{1}' -f $revision.Role, $revision.Revision.Substring(0, 12))
    } else {
        Join-Path $runDirectory "builds/$($revision.Role)"
    }
}
$schedule = [Collections.Generic.List[object]]::new()
$index = 0
foreach ($block in 1..2) {
    $pattern = if ($block -eq 1) { 'ABBA' } else { 'BAAB' }
    for ($position = 0; $position -lt 4; $position++) {
        $role = if ($pattern[$position] -eq 'A') { 'baseline' } else { 'candidate' }
        $schedule.Add([ordered]@{ Index = ++$index; Block = $block; Pattern = $pattern; Position = $position + 1; Role = $role })
    }
}
if ($PlanOnly) {
    [ordered]@{ Classification = 'diagnostic-only'; OutputDirectory = $runDirectory
        Revisions = @($revisions); CommonOverlays = @($overlays); Schedule = @($schedule)
        BuildArguments = @('build', '--release', '--locked', '--offline', '-j', '1', '--example', 'render_view_workload_probe', '--features', $features)
        ProbeArguments = @('--output', '<unique-result.json>', '--warmup-frames', "$WarmupFrames", '--measure-frames', "$MeasureFrames") + $diagnosticArguments
        Backend = $Backend; WarmupFrames = $WarmupFrames; MeasureFrames = $MeasureFrames
        DiagnosticImages = [bool]$DiagnosticImages
    } | ConvertTo-Json -Depth 12
    return
}
if (Test-Path -LiteralPath $runDirectory) { throw "Result directory already exists; choose a fresh directory: $runDirectory" }
if ([Environment]::GetEnvironmentVariable('CARGO_BUILD_TARGET')) {
    throw 'CARGO_BUILD_TARGET must be unset for this native headless diagnostic.'
}
$null = New-Item -ItemType Directory -Path $runDirectory
$manifest = [ordered]@{
    SchemaVersion = 1; Classification = 'diagnostic-only'; FormalNoninferiority = $false
    RunnerSha256 = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash
    StartedUtc = [DateTime]::UtcNow.ToString('O'); CompletedUtc = $null; Status = 'running'; Error = $null
    Revisions = @($revisions); CommonOverlays = @($overlays); Schedule = @($schedule)
    WarmupFrames = $WarmupFrames; MeasureFrames = $MeasureFrames; Backend = $Backend; Features = $features
    DiagnosticImages = [bool]$DiagnosticImages
    Rustc = Read-NativeTool $rustcPath @('--version', '--verbose')
    Cargo = Read-NativeTool $cargoPath @('--version', '--verbose')
    Os = [Runtime.InteropServices.RuntimeInformation]::OSDescription
    Architecture = [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString()
    LogicalProcessors = [Environment]::ProcessorCount
    ProcessorIdentifier = [Environment]::GetEnvironmentVariable('PROCESSOR_IDENTIFIER')
    BuildEnvironment = [ordered]@{}
    Commands = [Collections.Generic.List[object]]::new(); Results = [Collections.Generic.List[object]]::new()
}
foreach ($name in @('RUSTUP_TOOLCHAIN', 'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS',
    'CARGO_PROFILE_RELEASE_OPT_LEVEL', 'CARGO_PROFILE_RELEASE_LTO', 'CARGO_PROFILE_RELEASE_CODEGEN_UNITS',
    'CARGO_PROFILE_RELEASE_DEBUG', 'CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS', 'CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS')) {
    $manifest.BuildEnvironment[$name] = [Environment]::GetEnvironmentVariable($name)
}
$manifest.BuildEnvironment['CARGO_INCREMENTAL'] = '0'
$manifest.BuildEnvironment['CARGO_NET_OFFLINE'] = 'true'
$manifest.BuildEnvironment['CARGO_BUILD_JOBS'] = '1'
$measurements = [Collections.Generic.List[object]]::new()
$script:adapterIdentity = $null
Save-Manifest
try {
    foreach ($revision in $revisions) {
        $archivePath = Join-Path $runDirectory "$($revision.Role).tar"
        Invoke-RecordedProcess "archive-$($revision.Role)" $gitPath @('-C', $repoRoot,
            'archive', '--format=tar', "--output=$archivePath", $revision.Revision) $repoRoot
        $revision.ArchiveSha256 = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash
        $null = New-Item -ItemType Directory -Path $revision.SnapshotPath
        Invoke-RecordedProcess "extract-$($revision.Role)" $tarPath @('-xf', $archivePath, '-C', $revision.SnapshotPath) $repoRoot
        foreach ($overlay in $overlays) {
            if ((Get-FileHash -LiteralPath $overlay.SourcePath -Algorithm SHA256).Hash -cne $overlay.Sha256) {
                throw "Common measurement source changed during snapshot preparation: $($overlay.RelativePath)"
            }
            $overlayDestination = Join-Path $revision.SnapshotPath $overlay.RelativePath
            Copy-Item -LiteralPath $overlay.SourcePath -Destination $overlayDestination -Force
            if ((Get-FileHash -LiteralPath $overlayDestination -Algorithm SHA256).Hash -cne $overlay.Sha256) {
                throw "Copied measurement source differs from CommonOverlays: $($overlay.RelativePath)"
            }
        }
        $revision.SourceInventorySha256 = Write-SourceInventory $revision.SnapshotPath (Join-Path $runDirectory "$($revision.Role).sources.before.sha256")
        $revision.CargoManifestSha256 = (Get-FileHash -LiteralPath (Join-Path $revision.SnapshotPath 'Cargo.toml') -Algorithm SHA256).Hash
        $revision.CargoLockSha256 = (Get-FileHash -LiteralPath (Join-Path $revision.SnapshotPath 'Cargo.lock') -Algorithm SHA256).Hash
        Invoke-RecordedProcess "build-$($revision.Role)" $cargoPath @('build', '--release', '--locked', '--offline', '-j', '1',
            '--manifest-path', (Join-Path $revision.SnapshotPath 'Cargo.toml'), '--target-dir', $revision.TargetPath,
            '--example', 'render_view_workload_probe', '--features', $features) $revision.SnapshotPath @{
                CARGO_INCREMENTAL = '0'; CARGO_NET_OFFLINE = 'true'; CARGO_BUILD_JOBS = '1'; CARGO_TARGET_DIR = $revision.TargetPath
            }
        $extension = if ($IsWindows) { '.exe' } else { '' }
        $revision.BinaryPath = Join-Path $revision.TargetPath "release/examples/render_view_workload_probe$extension"
        $revision.BinarySha256 = (Get-FileHash -LiteralPath $revision.BinaryPath -Algorithm SHA256).Hash
        Save-Manifest
    }
    foreach ($run in $schedule) {
        $revision = $revisions | Where-Object { $_.Role -ceq $run.Role } | Select-Object -First 1
        $name = 'run-{0:D2}-block-{1}-{2}-{3}' -f $run.Index, $run.Block, $run.Pattern, $run.Role
        $resultPath = Join-Path $runDirectory "$name.json"
        if ((Get-FileHash -LiteralPath $revision.BinaryPath -Algorithm SHA256).Hash -cne $revision.BinarySha256) {
            throw "Measurement binary changed after build: $($revision.Role)"
        }
        $probeArguments = @('--output', $resultPath,
            '--warmup-frames', "$WarmupFrames", '--measure-frames', "$MeasureFrames") + $diagnosticArguments
        Invoke-RecordedProcess $name $revision.BinaryPath $probeArguments $revision.SnapshotPath @{
                WGPU_BACKEND = $Backend; WGPU_BACKENDS = $Backend; MYTH_ASSET_PATH = $null
            }
        $result = Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json -Depth 100
        Assert-Result $result $name
        $manifest.Results.Add([ordered]@{ Index = $run.Index; Block = $run.Block; Pattern = $run.Pattern
            Position = $run.Position; Role = $run.Role; File = [IO.Path]::GetFileName($resultPath)
            Sha256 = (Get-FileHash -LiteralPath $resultPath -Algorithm SHA256).Hash; Valid = $true })
        foreach ($workload in $result.workloads) {
            $totals = @($workload.gpu.samples | ForEach-Object { [double]$_.total_ns })
            $passMetrics = for ($passIndex = 0; $passIndex -lt @($workload.gpu.pass_names).Count; $passIndex++) {
                [ordered]@{ Name = $workload.gpu.pass_names[$passIndex]; Samples = @($workload.gpu.samples).Count
                    MeanNs = Get-Mean @($workload.gpu.samples | ForEach-Object { [double]$_.pass_ns[$passIndex] }) }
            }
            $measurements.Add([ordered]@{ Index = $run.Index; Block = $run.Block; Role = $run.Role; Workload = $workload.name
                GpuMeanNs = Get-Mean $totals; GpuMedianNs = Get-Median $totals; GpuPasses = @($passMetrics)
                GpuUploadPrefixMeanNs = Get-Mean @($workload.gpu.samples | ForEach-Object { [double]$_.upload_prefix_ns })
                CpuRetained = $workload.cpu_retained; ColdGpuAllocations = $workload.cold_gpu_allocations
                WarmGpuAllocations = $workload.warm_gpu_allocations; ExecutionPassNames = $workload.execution_pass_names
                ResourceNames = $workload.resource_names; Pixels = $workload.pixels; Gaussian = $workload.gaussian })
        }
        $measurements | ConvertTo-Json -Depth 50 |
            Set-Content -LiteralPath (Join-Path $runDirectory 'process-metrics.json') -Encoding utf8
        Save-Manifest
    }
    foreach ($revision in $revisions) {
        $afterHash = Write-SourceInventory $revision.SnapshotPath (Join-Path $runDirectory "$($revision.Role).sources.after.sha256")
        if ($afterHash -cne $revision.SourceInventorySha256) { throw "$($revision.Role) source snapshot changed during measurement." }
    }
    foreach ($result in $manifest.Results) {
        if ((Get-FileHash -LiteralPath (Join-Path $runDirectory $result.File) -Algorithm SHA256).Hash -cne $result.Sha256) {
            throw "Raw result was modified during capture: $($result.File)"
        }
    }
    Save-Comparison
    $manifest.Status = 'complete'
} catch {
    $manifest.Status = 'failed'
    $manifest.Error = $_.Exception.Message
    throw
} finally {
    $manifest.CompletedUtc = [DateTime]::UtcNow.ToString('O')
    Save-Manifest
    Write-Host "Diagnostic capture $($manifest.Status): $runDirectory"
}
