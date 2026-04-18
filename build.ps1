@echo off
REM Build script for ModelRadar (Windows)
REM Requires Python 3.10+ and uv

echo Building ModelRadar...

REM Install uv if not available
where uv >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo Installing uv...
    powershell -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set PATH=%USERPROFILE%\.local\bin;%PATH%
)

REM Create virtual environment
uv venv .venv
call .venv\Scripts\activate.bat

REM Install dependencies
uv sync

REM Run tests
echo Running tests...
python -m pytest tests\ -v

REM Build distribution
echo Building distribution...
uv build

echo Build complete! Distribution in dist\
