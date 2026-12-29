[CmdletBinding()]
param(
    [ValidateSet("Instrument", "Run", "Merge", "Optimized")]
    [string]$Mode = "Instrument",
    [string]$Target = "x86_64-pc-windows-msvc",
    [string]$Executable,
    [string[]]$Arguments = @()
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$profileDirectory = Join-Path $repoRoot "target\pgo-data"
$mergedProfile = Join-Path $profileDirectory "merged.profdata"

function Get-ReleaseExecutable {
    $targetDirectory = if ($env:CARGO_TARGET_DIR) {
        $env:CARGO_TARGET_DIR
    } else {
        Join-Path $repoRoot "target"
    }
    Join-Path (Join-Path (Join-Path $targetDirectory $Target) "release") "perfect-world-explorer.exe"
}

function Invoke-ReleaseBuild([string]$ProfileFlag, [string]$ProfilePath) {
    $oldRustFlags = $env:RUSTFLAGS
    try {
        $profileOption = '-C ' + $ProfileFlag + '="' + $ProfilePath + '"'
        $env:RUSTFLAGS = if ([string]::IsNullOrWhiteSpace($oldRustFlags)) {
            $profileOption
        } else {
            "$oldRustFlags $profileOption"
        }
        Write-Host "Building release target $Target with $ProfileFlag..."
        & cargo build --locked --release --target $Target --bin perfect-world-explorer
        if ($LASTEXITCODE -ne 0) {
            throw "Cargo release build failed with exit code $LASTEXITCODE."
        }
    } finally {
        $env:RUSTFLAGS = $oldRustFlags
    }
}

function Find-LlvmProfdata {
    $sysroot = (& rustc --print sysroot).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($sysroot)) {
        throw "Could not locate the Rust compiler sysroot."
    }
    $hostLine = (& rustc -vV | Select-String "^host:").ToString()
    $rustHost = ($hostLine -split ":", 2)[1].Trim()
    $candidate = Join-Path $sysroot "lib\rustlib\$rustHost\bin\llvm-profdata.exe"
    if (Test-Path $candidate) {
        return $candidate
    }

    Write-Host "Installing the Rust LLVM tools component..."
    & rustup component add llvm-tools-preview
    if ($LASTEXITCODE -ne 0) {
        throw "Could not install llvm-tools-preview. Install it with: rustup component add llvm-tools-preview"
    }
    if (Test-Path $candidate) {
        return $candidate
    }
    $found = Get-ChildItem (Join-Path $sysroot "lib\rustlib") -Filter "llvm-profdata.exe" -Recurse -File |
        Select-Object -First 1
    if ($found) {
        return $found.FullName
    }
    throw "llvm-profdata.exe was not found under the Rust sysroot."
}

Push-Location $repoRoot
try {
    switch ($Mode) {
        "Instrument" {
            if (Test-Path $profileDirectory) {
                Remove-Item $profileDirectory -Recurse -Force
            }
            New-Item $profileDirectory -ItemType Directory -Force | Out-Null
            Invoke-ReleaseBuild "profile-generate" $profileDirectory
            $built = Get-ReleaseExecutable
            if (-not (Test-Path $built)) {
                throw "Instrumented executable was not found at $built."
            }
            Write-Host ""
            Write-Host "Instrumented executable: $built"
            Write-Host "Next: run this script with -Mode Run, load your usual client/world, exercise a representative route, then exit normally."
        }
        "Run" {
            $built = if ($Executable) { $Executable } else { Get-ReleaseExecutable }
            if (-not (Test-Path $built)) {
                throw "Executable not found: $built. Run -Mode Instrument first."
            }
            New-Item $profileDirectory -ItemType Directory -Force | Out-Null
            $env:LLVM_PROFILE_FILE = Join-Path $profileDirectory "%p-%m.profraw"
            Write-Host "Running instrumented viewer. Exit normally to flush the profile."
            Write-Host "Profile destination: $profileDirectory"
            & $built @Arguments
            if ($LASTEXITCODE -ne 0) {
                throw "Instrumented viewer exited with code $LASTEXITCODE."
            }
        }
        "Merge" {
            $profiles = @(Get-ChildItem $profileDirectory -Filter "*.profraw" -File -ErrorAction SilentlyContinue)
            if ($profiles.Count -eq 0) {
                throw "No .profraw profiles found in $profileDirectory. Run the instrumented viewer with -Mode Run and exit normally."
            }
            $profdata = Find-LlvmProfdata
            if (Test-Path $mergedProfile) {
                Remove-Item $mergedProfile -Force
            }
            $inputs = @($profiles | ForEach-Object { $_.FullName })
            Write-Host "Merging $($inputs.Count) profile run(s)..."
            & $profdata merge -sparse -o $mergedProfile @inputs
            if ($LASTEXITCODE -ne 0) {
                throw "llvm-profdata merge failed with exit code $LASTEXITCODE."
            }
            Write-Host "Merged profile: $mergedProfile"
        }
        "Optimized" {
            if (-not (Test-Path $mergedProfile)) {
                throw "Merged profile not found at $mergedProfile. Run -Mode Merge first."
            }
            Invoke-ReleaseBuild "profile-use" $mergedProfile
            Write-Host "Profile-guided release build complete: $(Get-ReleaseExecutable)"
        }
    }
} finally {
    Pop-Location
}
