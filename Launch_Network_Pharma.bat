@echo off
setlocal
cd /d "%~dp0"

echo =======================================================
echo     NetPhAn - Network Pharmacology Analyzer (AI Edition)
echo =======================================================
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

:: Suppress OpenMP duplicate DLL collision (PyTorch / NumPy / SciPy conflict 0xC0000005)
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONFAULTHANDLER=1"
set "MPLCONFIGDIR=%~dp0.matplotlib_cache"

echo Initializing modern GUI and Multithreaded engine...
echo Using Python: %PYTHON_EXE%
echo Please wait...
echo.

"%PYTHON_EXE%" "%~dp0network_pharmacology_platform.py"
set "APP_ERR=%ERRORLEVEL%"
if %APP_ERR% neq 0 (
    if %APP_ERR% neq -1073741819 (
        echo.
        echo [ERROR] Application exited with error code %APP_ERR%.
    )
)


echo.
pause
