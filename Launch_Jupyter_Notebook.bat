@echo off
setlocal
cd /d "%~dp0"

echo ======================================================================
echo     NetPhAn Jupyter Notebook Workstation (AI Edition)
echo     Interactive ipywidgets Dashboard & Programmatic Pipeline
echo ======================================================================
echo.

:: Detect Python executable (check current drive first, then F:, D:, and system PATH)
set "PYTHON_DIR=%~d0\Portable_python_3.10_new\App\Python"
if not exist "%PYTHON_DIR%\python.exe" set "PYTHON_DIR=F:\Portable_python_3.10_new\App\Python"
if not exist "%PYTHON_DIR%\python.exe" set "PYTHON_DIR=D:\Portable_python_3.10_new\App\Python"

if exist "%PYTHON_DIR%\python.exe" (
    set "PYTHON_EXE=%PYTHON_DIR%\python.exe"
    set "PATH=%PYTHON_DIR%;%PYTHON_DIR%\Scripts;%PATH%"
) else (
    set "PYTHON_EXE=python.exe"
)
set "PYTHONPATH=%~dp0;%PYTHONPATH%"

:: Suppress OpenMP duplicate DLL collision (0xC0000005) and set local matplotlib cache
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONFAULTHANDLER=1"
set "MPLCONFIGDIR=%~dp0.matplotlib_cache"


echo Launching Jupyter Notebook server...
echo Using Python: %PYTHON_EXE%
echo Notebook: Network_Pharmacology_Workflow.ipynb
echo Please wait a moment for the browser to open...
echo.

"%PYTHON_EXE%" -m notebook "%~dp0Network_Pharmacology_Workflow.ipynb"
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Jupyter Notebook exited with error code %ERRORLEVEL%.
)

echo.
pause
