param(
    [string]$OutputDirectory,
    [string]$TargetDirectory = "",
    [switch]$Gpu,
    [switch]$Native,
    [ValidateSet("Core", "Content")][string]$Suite = "Core"
)
$ErrorActionPreference = "Stop"
$contentSuite = $Suite -eq "Content"
if (-not $PSBoundParameters.ContainsKey("OutputDirectory")) {
    $OutputDirectory = if ($contentSuite) { "output/terrain-p6-p8-validation" } else { "output/terrain-validation" }
}
$terrainRepo = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$terrainEnvironment = @{}
foreach ($terrainKey in @("TEMP", "TMP", "CARGO_TARGET_DIR", "CARGO_PROFILE_DEV_DEBUG", "CARGO_PROFILE_TEST_DEBUG", "CARGO_INCREMENTAL", "RUST_LOG", "MYTH_TERRAIN_PREVIEW_CAPTURE")) {
    $terrainEnvironment[$terrainKey] = [Environment]::GetEnvironmentVariable($terrainKey, "Process")
}
Push-Location $terrainRepo
try {
    $terrainOutput = [System.IO.Path]::GetFullPath($OutputDirectory)
    New-Item -ItemType Directory -Force -Path $terrainOutput | Out-Null
    $terrainTemp = Join-Path $terrainOutput "tmp"
    New-Item -ItemType Directory -Force -Path $terrainTemp | Out-Null
    $env:TEMP = $terrainTemp
    $env:TMP = $terrainTemp
    if ($TargetDirectory) { $env:CARGO_TARGET_DIR = [System.IO.Path]::GetFullPath($TargetDirectory) }
    $env:CARGO_PROFILE_DEV_DEBUG = "0"
    $env:CARGO_PROFILE_TEST_DEBUG = "0"
    $env:CARGO_INCREMENTAL = "0"
    $env:RUST_LOG = "myth_render::core::context=debug"
    function Invoke-TerrainCargo([string]$Name, [string[]]$Arguments) {
        & cargo @Arguments 2>&1 | Tee-Object -FilePath (Join-Path $terrainOutput "$Name.log")
        if ($LASTEXITCODE -ne 0) { throw "Terrain validation failed: $Name (exit $LASTEXITCODE)" }
    }
    Invoke-TerrainCargo "cpu" @("test", "-p", "myth_terrain", "--all-targets")
    Invoke-TerrainCargo "cpu-clippy" @("clippy", "-p", "myth_terrain", "--all-targets", "--", "-D", "warnings")
    if ($contentSuite) {
        Invoke-TerrainCargo "content-streaming" @("test", "-p", "myth_assets", "--features", "terrain,http", "--test", "terrain_content_streaming", "--test", "terrain_linear_streaming", "--", "--test-threads=1", "--nocapture")
        Invoke-TerrainCargo "terrain-regression" @("test", "-p", "myth_assets", "--features", "terrain,http", "--test", "terrain_runtime", "--test", "terrain_collision_streaming", "--test", "terrain_material", "--test", "terrain_streaming", "--", "--test-threads=1")
        Invoke-TerrainCargo "content-state" @("test", "-p", "myth_app", "--features", "terrain", "--test", "terrain_content_state")
        Invoke-TerrainCargo "content-state-fault" @("test", "-p", "myth_app", "--features", "terrain", "--lib", "terrain_content_state")
        Invoke-TerrainCargo "linear-walk" @("test", "--features", "terrain", "--test", "terrain_linear_walk", "--", "--test-threads=1")
    } else {
        Invoke-TerrainCargo "collision" @("test", "-p", "myth_resources", "--features", "terrain", "--test", "terrain_collision", "--test", "triangle_collision")
        Invoke-TerrainCargo "streaming-material" @("test", "-p", "myth_assets", "--features", "terrain,http", "--test", "terrain_runtime", "--test", "terrain_collision_streaming", "--test", "terrain_material", "--test", "terrain_material_transition", "--test", "terrain_streaming", "--", "--nocapture")
        Invoke-TerrainCargo "scene" @("test", "-p", "myth_scene", "--features", "terrain", "--test", "terrain_lifecycle")
    }
    Invoke-TerrainCargo "scene-io" @("test", "-p", "myth_scene_io", "--features", "terrain,3dgs", "--tests")
    Invoke-TerrainCargo "scene-io-disabled" @("test", "-p", "myth_scene_io", "--no-default-features", "--test", "terrain")
    if ($contentSuite) {
        Invoke-TerrainCargo "editor-packaging" @("test", "-p", "myth_editor", "--lib", "project::terrain_assets")
        Invoke-TerrainCargo "editor-recovery" @("test", "-p", "myth_editor", "--test", "recovery", "--", "--test-threads=1")
        Invoke-TerrainCargo "editor-authoring" @("test", "-p", "myth_editor", "--test", "terrain_authoring")
        Invoke-TerrainCargo "editor-preview" @("test", "-p", "myth_editor", "--lib", "terrain_preview_uses_one_scene")
        Invoke-TerrainCargo "editor-check" @("check", "-p", "myth_editor", "--all-targets")
        Invoke-TerrainCargo "engine-minimal" @("check", "-p", "myth-engine", "--no-default-features")
    } else {
        Invoke-TerrainCargo "walk" @("test", "--features", "terrain", "--test", "terrain_walk")
        Invoke-TerrainCargo "shader" @("test", "-p", "myth_render", "--features", "terrain", "terrain_pbr_prepass_shadow_and_morph_variants_validate", "--lib")
        Invoke-TerrainCargo "engine-minimal" @("check", "-p", "myth-engine", "--no-default-features")
        Invoke-TerrainCargo "editor-check" @("check", "-p", "myth_editor", "--all-targets")
        Invoke-TerrainCargo "p2-example-check" @("check", "--example", "terrain_streaming", "--features", "terrain,scene-io")
    }
    if ($Gpu -or $Native) {
        if ($contentSuite) {
            $env:MYTH_TERRAIN_PREVIEW_CAPTURE = Join-Path $terrainOutput "editor-terrain-preview.png"
            Invoke-TerrainCargo "editor-preview-gpu" @("test", "-p", "myth_editor", "--lib", "terrain_preview_gpu_renders_the_candidate_before_apply", "--", "--ignored", "--test-threads=1", "--nocapture")
            Invoke-TerrainCargo "gpu-regression" @("test", "-p", "myth_render", "--features", "terrain,3dgs,debug_view", "terrain_", "--lib", "--", "--test-threads=1", "--nocapture")
            $example = "terrain_ecosystem"
            Invoke-TerrainCargo "ecosystem-build" @("build", "--example", $example, "--features", "terrain,rdg_bench_support")
        } else {
            Invoke-TerrainCargo "gpu-behavior" @("test", "-p", "myth_render", "--features", "terrain,3dgs,debug_view", "terrain_", "--lib", "--", "--test-threads=1", "--nocapture")
            $example = "terrain_world"
            Invoke-TerrainCargo "build-world" @("build", "--example", $example, "--features", "terrain")
        }
        $terrainTarget = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $terrainRepo "target" }
        $terrainExecutable = Join-Path $terrainTarget "debug/examples/$example.exe"
        foreach ($terrainVariant in @("hf", "basic", "high-address")) {
            $terrainArguments = @("--headless", "--output", (Join-Path $terrainOutput $terrainVariant))
            if ($terrainVariant -eq "basic") { $terrainArguments += "--basic" }
            if ($terrainVariant -eq "high-address") { $terrainArguments += "--high-address" }
            & $terrainExecutable @terrainArguments 2>&1 | Tee-Object -FilePath (Join-Path $terrainOutput "$terrainVariant.log")
            if ($LASTEXITCODE -ne 0) { throw "Terrain GPU walkthrough failed: $terrainVariant" }
        }
        if ($Native) {
            & $terrainExecutable --output (Join-Path $terrainOutput "native") 2>&1 | Tee-Object -FilePath (Join-Path $terrainOutput "native.log")
            if ($LASTEXITCODE -ne 0) { throw "Terrain native walkthrough failed" }
        }
    }
    Write-Host "Terrain validation finished. Evidence: $terrainOutput"
} finally {
    foreach ($terrainKey in $terrainEnvironment.Keys) {
        Set-Item -LiteralPath "Env:$terrainKey" -Value $terrainEnvironment[$terrainKey]
    }
    Pop-Location
}
