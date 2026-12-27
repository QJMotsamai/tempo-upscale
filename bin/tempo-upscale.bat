@echo off
rem Run directly from a source checkout on Windows.
set "ROOT=%~dp0.."
if defined PYTHONPATH (
    set "PYTHONPATH=%ROOT%;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%ROOT%"
)
python -m tempo_upscale.cli %*
