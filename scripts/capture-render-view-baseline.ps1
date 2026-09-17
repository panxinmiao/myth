#requires -Version 7.2

<#
.SYNOPSIS
    Captures non-overwriting CPU baselines for the render-view refactor.
.DESCRIPTION
    Runs existing benchmarks serially, with the locked offline dependency set.
    SourceRoot can be an isolated checkout; this script never changes revisions.
    Builds default to a target directory isolated by the resolved source commit.
    CargoTargetDirectory remains an explicit override; do not share an override
    between revisions, because timestamp-based freshness can reuse stale local
    workspace artifacts from another checkout.
    Quick selects a small measured workload, not a formal performance gate.
.EXAMPLE
    pwsh scripts/capture-render-view-baseline.ps1 -Stage before -Case Quick -PlanOnly
.EXAMPLE
    pwsh scripts/capture-render-view-baseline.ps1 -Stage before -Case Quick `
        -SourceRoot 'D:/baseline source' -CargoTargetDirectory 'D:/myth-engine/target/baseline-build'
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateSet('before', 'after')]
    [string]$Stage,

    [ValidateSet('Quick', 'Full')]
    [string]$Case = 'Quick',

    [ValidateSet('All', 'RenderWorld', 'Morph', 'Allocations')]
    [string]$Suite = 'All',

    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')]
    [string]$Label = 'multiview',

    [string]$SourceRoot = '',
    [string]$CargoTargetDirectory = '',
    [string]$GitExecutable = 'git',

    [ValidateRange(1, 86400)]
    [int]$ProcessTimeoutSeconds = 3600,

    [switch]$AllowDirty,
    [switch]$PlanOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$scriptRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$sourceDirectory = if ($SourceRoot) { [IO.Path]::GetFullPath($SourceRoot) } else { $scriptRoot }

function Get-ToolPath([string]$Name) {
    $command = Get-Command $Name -CommandType Application -ErrorAction Stop | Select-Object -First 1
    return $command.Source
}

function Invoke-ReadOnlyTool([string]$Executable, [string[]]$Arguments) {
    Push-Location -LiteralPath $sourceDirectory
    try {
        $lines = & $Executable @Arguments 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "$Executable failed with exit code ${LASTEXITCODE}: $($lines -join [Environment]::NewLine)"
        }
        return ($lines -join [Environment]::NewLine).Trim()
    } finally {
        Pop-Location
    }
}

function Get-SourceStamp {
    $gitSourceDirectory = $sourceDirectory.Replace('\', '/')
    return [ordered]@{
        # Trust only this explicitly selected checkout for read-only metadata;
        # alternate-user worktrees must not require a global git config edit.
        Revision = Invoke-ReadOnlyTool $gitPath @('-c', "safe.directory=$gitSourceDirectory", '-C', $sourceDirectory, 'rev-parse', 'HEAD')
        Status = Invoke-ReadOnlyTool $gitPath @('-c', "safe.directory=$gitSourceDirectory", '-C', $sourceDirectory, 'status', '--porcelain=v1', '--untracked-files=normal')
        CargoLockSha256 = (Get-FileHash -LiteralPath (Join-Path $sourceDirectory 'Cargo.lock') -Algorithm SHA256).Hash
        WorkspaceManifestSha256 = (Get-FileHash -LiteralPath (Join-Path $sourceDirectory 'Cargo.toml') -Algorithm SHA256).Hash
    }
}

function Save-Manifest {
    $manifest | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $runDirectory 'manifest.json') -Encoding utf8
}

function Invoke-Benchmark([string]$Name, [string[]]$Arguments) {
    $stdoutPath = Join-Path $runDirectory "$Name.stdout.log"
    $stderrPath = Join-Path $runDirectory "$Name.stderr.log"
    $record = [ordered]@{
        Name = $Name
        Executable = $cargoPath
        Arguments = $Arguments
        StartedUtc = [DateTime]::UtcNow.ToString('O')
        ElapsedSeconds = $null
        ExitCode = $null
        Stdout = [IO.Path]::GetFileName($stdoutPath)
        Stderr = [IO.Path]::GetFileName($stderrPath)
    }
    $manifest.Commands.Add($record)
    Save-Manifest
    Write-Host "Running $Name; logs: $runDirectory"

    $startInfo = [Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $cargoPath
    $startInfo.WorkingDirectory = $sourceDirectory
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    foreach ($argument in $Arguments) { $startInfo.ArgumentList.Add($argument) }
    # Child-only overrides leave the calling shell unchanged. Each capture gets
    # its own Criterion tree, so after/failed runs cannot overwrite before data.
    $startInfo.Environment['CARGO_INCREMENTAL'] = '0'
    $startInfo.Environment['CRITERION_HOME'] = Join-Path $runDirectory 'criterion'
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    $stdout = [IO.FileStream]::new($stdoutPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::ReadWrite, 1)
    $stderr = [IO.FileStream]::new($stderrPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::ReadWrite, 1)
    $watch = [Diagnostics.Stopwatch]::StartNew()
    try {
        if (-not $process.Start()) { throw "Could not start $Name." }
        # Async copies drain both pipes concurrently and persist partial logs.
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

$gitPath = Get-ToolPath $GitExecutable
$cargoPath = Get-ToolPath 'cargo'
$rustcPath = Get-ToolPath 'rustc'
if (-not (Test-Path -LiteralPath (Join-Path $sourceDirectory 'Cargo.lock') -PathType Leaf)) {
    throw "SourceRoot must contain Myth's Cargo.lock: $sourceDirectory"
}
$initialStamp = Get-SourceStamp
if ($initialStamp.Status -and -not $AllowDirty) {
    throw 'SourceRoot is dirty. Use an isolated clean checkout for a baseline, or explicitly use -AllowDirty for non-authoritative local experiments.'
}
# Resolve the source identity before choosing a build directory. Separate
# checkouts may contain identical timestamps, so their local crate artifacts
# must not share Cargo's freshness cache. PlanOnly computes this path but never
# creates it or invokes Cargo; explicit overrides remain the caller's choice.
$targetDirectory = if ($CargoTargetDirectory) {
    [IO.Path]::GetFullPath($CargoTargetDirectory)
} else {
    Join-Path $scriptRoot "target/render-view-builds/$($initialStamp.Revision)"
}

$commonArguments = @('bench', '--locked', '--offline', '--profile', 'release', '-j', '1',
    '--manifest-path', (Join-Path $sourceDirectory 'Cargo.toml'), '--target-dir', $targetDirectory,
    '--no-default-features', '--features', 'winit,gltf,http,advanced_noise,rdg_bench_support')
$plan = [Collections.Generic.List[object]]::new()
if ($Suite -in @('All', 'RenderWorld')) {
    $arguments = $commonArguments + @('--bench', 'rdg_render_world_bench', '--', '--noplot')
    if ($Case -eq 'Quick') { $arguments += '^M79_RenderWorld_StaticWarm_Scaling/scene_sources/(1|10000)$' }
    $plan.Add([ordered]@{ Name = 'render-world'; Arguments = $arguments })
}
if ($Suite -in @('All', 'Morph')) {
    $arguments = $commonArguments + @('--bench', 'rdg_morph_cpu_bench', '--', '--noplot')
    if ($Case -eq 'Quick') { $arguments += '^MorphPrepareCpu/steady_same_indices/active_(1|32)$' }
    $plan.Add([ordered]@{ Name = 'morph'; Arguments = $arguments })
}
if ($Suite -in @('All', 'Allocations')) {
    # This executable has no filtering CLI; always run its complete assertion set.
    $plan.Add([ordered]@{ Name = 'allocations'; Arguments = $commonArguments + @('--bench', 'rdg_allocation_probe') })
}

if ($PlanOnly) {
    [ordered]@{ Source = $initialStamp; SourceRoot = $sourceDirectory; CargoTargetDirectory = $targetDirectory; Commands = $plan } |
        ConvertTo-Json -Depth 8
    return
}

$runName = '{0}-{1}-{2}-{3}-{4}' -f $Label, $Stage, $initialStamp.Revision.Substring(0, 12),
    [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'), [Guid]::NewGuid().ToString('N').Substring(0, 8)
$runDirectory = Join-Path $scriptRoot "target/render-view-baselines/$runName"
# No -Force: an accidental collision must fail, never replace baseline evidence.
$null = New-Item -ItemType Directory -Path $runDirectory
$manifest = [ordered]@{
    SchemaVersion = 1
    Stage = $Stage
    Case = $Case
    Suite = $Suite
    SourceRoot = $sourceDirectory
    Source = $initialStamp
    AuthoritativeSource = -not [bool]$initialStamp.Status
    CargoTargetDirectory = $targetDirectory
    StartedUtc = [DateTime]::UtcNow.ToString('O')
    Status = 'running'
    Rustc = Invoke-ReadOnlyTool $rustcPath @('--version', '--verbose')
    Cargo = Invoke-ReadOnlyTool $cargoPath @('--version', '--verbose')
    Os = [Runtime.InteropServices.RuntimeInformation]::OSDescription
    Architecture = [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture.ToString()
    LogicalProcessors = [Environment]::ProcessorCount
    ProcessorIdentifier = [Environment]::GetEnvironmentVariable('PROCESSOR_IDENTIFIER')
    BuildEnvironment = [ordered]@{}
    Commands = [Collections.Generic.List[object]]::new()
    CompletedUtc = $null
    Error = $null
}
# Record only build controls, never dump environment variables or credentials.
foreach ($name in @('RUSTUP_TOOLCHAIN', 'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'CARGO_BUILD_TARGET',
    'CARGO_PROFILE_RELEASE_OPT_LEVEL', 'CARGO_PROFILE_RELEASE_LTO', 'CARGO_PROFILE_RELEASE_CODEGEN_UNITS',
    'CARGO_PROFILE_RELEASE_DEBUG', 'CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS', 'CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS')) {
    $manifest.BuildEnvironment[$name] = [Environment]::GetEnvironmentVariable($name)
}
$manifest.BuildEnvironment['CARGO_INCREMENTAL'] = '0'
Copy-Item -LiteralPath (Join-Path $sourceDirectory 'Cargo.toml') -Destination (Join-Path $runDirectory 'Cargo.toml.snapshot')
Copy-Item -LiteralPath (Join-Path $sourceDirectory 'Cargo.lock') -Destination (Join-Path $runDirectory 'Cargo.lock.snapshot')
Save-Manifest
try {
    foreach ($item in $plan) { Invoke-Benchmark $item.Name $item.Arguments }
    $finalStamp = Get-SourceStamp
    if (($finalStamp | ConvertTo-Json -Compress) -ne ($initialStamp | ConvertTo-Json -Compress)) {
        throw 'Source identity/status changed during capture; retain this run only as invalid diagnostic evidence.'
    }
    $manifest.Status = 'complete'
} catch {
    $manifest.Status = 'failed'
    $manifest.Error = $_.Exception.Message
    throw
} finally {
    $manifest.CompletedUtc = [DateTime]::UtcNow.ToString('O')
    Save-Manifest
    Write-Host "Capture $($manifest.Status): $runDirectory"
}
