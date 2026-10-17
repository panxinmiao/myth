param(
    [string]$OutputDirectory = "output/terrain-p9-validation",
    [string]$FixtureDirectory = "output/terrain-p9-fixtures",
    [string]$TargetDirectory = "",
    [string]$PythonExecutable = "python",
    [ValidateRange(1, 16)][int]$FixtureWorkers = 4,
    [switch]$GenerateFixtures,
    [switch]$Gpu,
    [switch]$Native,
    [switch]$NvidiaTelemetry,
    [switch]$StationaryDiagnostic,
    [switch]$ExtendedRoutes
)
$ErrorActionPreference = "Stop"
$terrainRepo = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$terrainEnvironment = @{}
foreach ($terrainKey in @("TEMP", "TMP", "CARGO_TARGET_DIR", "CARGO_PROFILE_DEV_DEBUG", "CARGO_PROFILE_TEST_DEBUG", "CARGO_INCREMENTAL", "RUST_LOG")) {
    $terrainEnvironment[$terrainKey] = [Environment]::GetEnvironmentVariable($terrainKey, "Process")
}
Push-Location $terrainRepo
try {
    $terrainOutput = [System.IO.Path]::GetFullPath($OutputDirectory)
    $terrainFixtures = [System.IO.Path]::GetFullPath($FixtureDirectory)
    if ((Test-Path -LiteralPath $terrainOutput) -and @(Get-ChildItem -LiteralPath $terrainOutput -Force).Count -ne 0) {
        throw "Evidence directory is not empty. Choose a fresh OutputDirectory to preserve prior runs: $terrainOutput"
    }
    New-Item -ItemType Directory -Force -Path $terrainOutput | Out-Null
    New-Item -ItemType Directory -Force -Path $terrainFixtures | Out-Null
    $terrainTemp = Join-Path $terrainOutput "tmp"
    New-Item -ItemType Directory -Path $terrainTemp | Out-Null
    $env:TEMP = $terrainTemp
    $env:TMP = $terrainTemp
    if ($TargetDirectory) { $env:CARGO_TARGET_DIR = [System.IO.Path]::GetFullPath($TargetDirectory) }
    $env:CARGO_PROFILE_DEV_DEBUG = "0"
    $env:CARGO_PROFILE_TEST_DEBUG = "0"
    $env:CARGO_INCREMENTAL = "0"
    $env:RUST_LOG = "myth_render::core::context=debug"
    $terrainTarget = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $terrainRepo "target" }
    function Invoke-P9Command([string]$Name, [string]$Executable, [string[]]$Arguments) {
        & $Executable @Arguments 2>&1 | Tee-Object -FilePath (Join-Path $terrainOutput "$Name.log")
        if ($LASTEXITCODE -ne 0) { throw "P9 validation failed: $Name (exit $LASTEXITCODE)" }
    }
    function Confirm-P9Fixture([string]$Directory, [int]$Side) {
        $terrainReportPath = Join-Path $Directory "fixture-report.json"
        if (-not (Test-Path -LiteralPath $terrainReportPath -PathType Leaf)) {
            throw "Existing fixture lacks its authenticated creation report; it will not be overwritten: $Directory"
        }
        $terrainReport = Get-Content -LiteralPath $terrainReportPath -Raw | ConvertFrom-Json
        if ($terrainReport.side_tiles -ne $Side -or $terrainReport.version -ne 1 -or
            -not $terrainReport.all_payloads_read_back_verified -or -not $terrainReport.all_indices_read_back_verified) {
            throw "Existing fixture report does not match the verified scale profile: $Directory"
        }
        foreach ($terrainProfile in @("source", "cooked")) {
            $terrainRootPath = Join-Path $Directory "$terrainProfile.myth-terrain"
            $terrainExpected = $terrainReport."${terrainProfile}_root_sha256"
            $terrainActual = (Get-FileHash -LiteralPath $terrainRootPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($terrainActual -ne $terrainExpected) { throw "Fixture root SHA256 differs from its report: $terrainRootPath" }
            $terrainRoot = Get-Content -LiteralPath $terrainRootPath -Raw | ConvertFrom-Json
            if ($terrainRoot.grid.tile_cells -ne 256 -or $terrainRoot.grid.weight_cells -ne 32) {
                throw "Fixture page profile differs: $terrainRootPath"
            }
            # Root hashes authenticate index hashes. Check every referenced
            # file length before reuse; normal readers authenticate each index
            # and payload as it is visited. This is not a full-payload rescan.
            $terrainContainers = @($terrainRoot.regions | ForEach-Object { $_.container })
            if ($null -ne $terrainRoot.overview) { $terrainContainers += $terrainRoot.overview }
            foreach ($terrainContainer in $terrainContainers) {
                $terrainContainerPath = [System.IO.Path]::GetFullPath((Join-Path $Directory $terrainContainer.uri))
                $terrainPrefix = [System.IO.Path]::GetFullPath($Directory).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
                if (-not $terrainContainerPath.StartsWith($terrainPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                    throw "Fixture container escapes its package: $terrainContainerPath"
                }
                if ((Get-Item -LiteralPath $terrainContainerPath).Length -ne [long]$terrainContainer.byte_length) {
                    throw "Fixture container length differs: $terrainContainerPath"
                }
            }
        }
        return $terrainReport
    }
    function Invoke-P9Gpu([string]$Name, [string]$Executable, [string[]]$Arguments) {
        $terrainMonitor = $null
        try {
            if ($NvidiaTelemetry) {
                $terrainSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
                if ($null -ne $terrainSmi) {
                    $terrainCsv = Join-Path $terrainOutput "$Name-nvidia.csv"
                    $terrainMonitor = Start-Process -FilePath $terrainSmi.Source -WindowStyle Hidden -PassThru -ArgumentList @(
                        "--query-gpu=timestamp,name,pstate,temperature.gpu,utilization.gpu,clocks.current.graphics,clocks.current.memory,power.draw",
                        "--format=csv", "--loop-ms=200", ('--filename="{0}"' -f $terrainCsv)
                    ) -RedirectStandardError (Join-Path $terrainOutput "$Name-nvidia-errors.log")
                } else { Write-Warning "nvidia-smi unavailable; continuing without clock/power telemetry." }
            }
            Invoke-P9Command $Name $Executable $Arguments
        } finally {
            if ($null -ne $terrainMonitor) {
                $terrainMonitor.Refresh()
                if (-not $terrainMonitor.HasExited) { Stop-Process -Id $terrainMonitor.Id }
                $terrainMonitor.Dispose()
            }
        }
    }
    try {
        $terrainProcessors = @(Get-CimInstance Win32_Processor -ErrorAction Stop | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors)
    } catch {
        $terrainProcessors = @([ordered]@{
            Name = [Microsoft.Win32.Registry]::GetValue("HKEY_LOCAL_MACHINE\HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString", "Unknown")
            NumberOfLogicalProcessors = [Environment]::ProcessorCount
            source = "registry fallback; physical core count unavailable"
        })
    }
    $terrainManifest = [ordered]@{
        started_utc = [DateTime]::UtcNow.ToString("o")
        commit = (& git -c safe.directory=$terrainRepo rev-parse HEAD | Out-String).Trim()
        rustc = (& rustc --version | Out-String).Trim()
        cargo = (& cargo --version | Out-String).Trim()
        os = [Environment]::OSVersion.VersionString
        processor = $terrainProcessors
        fixture_directory = $terrainFixtures
        output_directory = $terrainOutput
        gpu = [bool]$Gpu
        native = [bool]$Native
        extended_routes = [bool]$ExtendedRoutes
        build_mode = "release"
        cache_scope = "Fresh renderer/runtime. OS disk cache remains uncontrolled. Fixture creation may warm the filesystem cache."
        status = "running"
    }
    $terrainManifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $terrainOutput "run-manifest.json") -Encoding utf8
    & git -c safe.directory=$terrainRepo status --short | Set-Content -LiteralPath (Join-Path $terrainOutput "source-status.txt") -Encoding utf8
    Invoke-P9Command "cpu" "cargo" @("test", "-p", "myth_terrain", "--all-targets")
    Invoke-P9Command "terrain-runtime-regression" "cargo" @("test", "-p", "myth_assets", "--features", "terrain,http", "--test", "terrain_runtime", "--test", "terrain_streaming", "--test", "terrain_collision_streaming", "--test", "terrain_material", "--", "--test-threads=1")
    Invoke-P9Command "scale-fixture-build" "cargo" @("build", "--release", "-p", "myth_terrain", "--bin", "myth-terrain-scale")
    Invoke-P9Command "scale-runtime-build" "cargo" @("build", "--release", "--example", "terrain_scale", "--example", "terrain_ecosystem", "--features", "terrain,rdg_bench_support")
    $terrainFixtureExecutable = Join-Path $terrainTarget "release/myth-terrain-scale.exe"
    $terrainScaleExecutable = Join-Path $terrainTarget "release/examples/terrain_scale.exe"
    $terrainEcosystemExecutable = Join-Path $terrainTarget "release/examples/terrain_ecosystem.exe"
    $terrainFixtureReports = @()
    foreach ($terrainSide in @(8, 64, 256)) {
        $terrainDirectory = Join-Path $terrainFixtures "world-$terrainSide"
        if (-not (Test-Path -LiteralPath $terrainDirectory)) {
            if (-not $GenerateFixtures) { throw "Fixture missing: $terrainDirectory. Pass -GenerateFixtures to create real source/cooked payloads." }
            Invoke-P9Command "fixture-$terrainSide" $terrainFixtureExecutable @($terrainDirectory, "--tiles", "$terrainSide", "--workers", "$FixtureWorkers")
        }
        $terrainFixtureReports += Confirm-P9Fixture $terrainDirectory $terrainSide
    }
    $terrainFixtureReports | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $terrainOutput "fixture-reports.json") -Encoding utf8
    Invoke-P9Command "large-world-local-edit" $terrainFixtureExecutable @("edit", (Join-Path $terrainFixtures "world-256/source.myth-terrain"), (Join-Path $terrainOutput "large-world-local-edit"))
    if ($Gpu -or $Native) {
        $terrainRuns = @()
        foreach ($terrainSide in @(8, 64, 256)) {
            $terrainRun = Join-Path $terrainOutput "scale-$terrainSide-hf"
            Invoke-P9Gpu "scale-$terrainSide-hf" $terrainScaleExecutable @("--headless", "--root", (Join-Path $terrainFixtures "world-$terrainSide/cooked.myth-terrain"), "--output", $terrainRun)
            $terrainRuns += $terrainRun
        }
        $terrainBasic = Join-Path $terrainOutput "scale-64-basic"
        Invoke-P9Gpu "scale-64-basic" $terrainScaleExecutable @("--headless", "--basic", "--root", (Join-Path $terrainFixtures "world-64/cooked.myth-terrain"), "--output", $terrainBasic)
        $terrainRuns += $terrainBasic
        if ($Native) {
            $terrainNative = Join-Path $terrainOutput "scale-64-native"
            Invoke-P9Gpu "scale-64-native" $terrainScaleExecutable @("--root", (Join-Path $terrainFixtures "world-64/cooked.myth-terrain"), "--output", $terrainNative)
            $terrainRuns += $terrainNative
        }
        Invoke-P9Gpu "ecosystem-hf" $terrainEcosystemExecutable @("--headless", "--sleep-ms", "0", "--warmup-ms", "12000", "--settled-frames", "160", "--warmup-frames", "40", "--output", (Join-Path $terrainOutput "ecosystem-hf"))
        if ($StationaryDiagnostic) {
            Invoke-P9Gpu "ecosystem-stationary" $terrainEcosystemExecutable @("--headless", "--stationary", "--sleep-ms", "0", "--warmup-ms", "12000", "--settled-frames", "160", "--warmup-frames", "40", "--output", (Join-Path $terrainOutput "ecosystem-stationary"))
        }
        Invoke-P9Command "scale-analysis" $PythonExecutable (@((Join-Path $terrainRepo "scripts/analyze-terrain-scale.py")) + $terrainRuns + @("--output", (Join-Path $terrainOutput "analysis")))
        Invoke-P9Command "ecosystem-analysis" $PythonExecutable @((Join-Path $terrainRepo "scripts/analyze-terrain-ecosystem.py"), (Join-Path $terrainOutput "ecosystem-hf"))
        if ($ExtendedRoutes) {
            $terrainExtendedRuns = @()
            foreach ($terrainOffset in @(32768, 63488)) {
                $terrainExtendedRun = Join-Path $terrainOutput "scale-256-offset-$terrainOffset-workflow"
                Invoke-P9Gpu "scale-256-offset-$terrainOffset-workflow" $terrainScaleExecutable @("--headless", "--warmup-ms", "0", "--route-offset-m", "$terrainOffset", "--root", (Join-Path $terrainFixtures "world-256/cooked.myth-terrain"), "--output", $terrainExtendedRun)
                $terrainExtendedRuns += $terrainExtendedRun
            }
            Invoke-P9Command "extended-route-analysis" $PythonExecutable (@((Join-Path $terrainRepo "scripts/analyze-terrain-scale.py")) + $terrainExtendedRuns + @("--output", (Join-Path $terrainOutput "extended-route-analysis")))
        }
    }
    $terrainManifest.status = "passed"
    $terrainManifest["completed_utc"] = [DateTime]::UtcNow.ToString("o")
    $terrainManifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $terrainOutput "run-manifest.json") -Encoding utf8
    Write-Host "P9 validation complete. Evidence: $terrainOutput"
} catch {
    if ($null -ne $terrainManifest) {
        $terrainManifest["status"] = "failed"
        $terrainManifest["error"] = $_.Exception.Message
        $terrainManifest["completed_utc"] = [DateTime]::UtcNow.ToString("o")
        $terrainManifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $terrainOutput "run-manifest.json") -Encoding utf8
    }
    throw
} finally {
    foreach ($terrainKey in $terrainEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($terrainKey, $terrainEnvironment[$terrainKey], "Process")
    }
    Pop-Location
}
