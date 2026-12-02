@echo off
setlocal

rem Run from the repository root without requiring extra environment variables.
cd /d "%~dp0.."
if errorlevel 1 (
    echo [Raywatcher] Failed to enter the repository root.
    exit /b 1
)

echo.
echo [Raywatcher] 1/3 cargo build --release --bin perfect-world-explorer
cargo build --release --bin perfect-world-explorer
if errorlevel 1 goto :failed

echo.
echo [Raywatcher] 2/3 cargo test --bin perfect-world-explorer
cargo test --bin perfect-world-explorer
if errorlevel 1 goto :failed

echo.
echo [Raywatcher] 3/3 cargo check --bins
cargo check --bins
if errorlevel 1 goto :failed

echo.
echo [Raywatcher] All build and test commands completed successfully.
exit /b 0

:failed
set "RESULT=%ERRORLEVEL%"
echo.
echo [Raywatcher] Build/test command failed with exit code %RESULT%.
exit /b %RESULT%
