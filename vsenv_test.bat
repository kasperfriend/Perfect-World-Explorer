@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio‚2\BuildTools\VC\Auxiliary\Buildcvars64.bat" >nul
cd /d E:\PWE_SOURCE\Perfect-World-Explorer
cargo test --bin perfect-world-explorer client_detect
