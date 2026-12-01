@echo off
REM ================================================================
REM build_extensions.bat
REM Compiles both CUDA extensions and installs torch-scatter.
REM Run this ONCE after setting up the Python environment.
REM
REM Requirements:
REM   - Visual Studio 2026 (or any VS) WITH "Desktop development with C++"
REM     workload installed (add via Visual Studio Installer -> Modify)
REM   - CUDA Toolkit 12.6
REM   - PyTorch 2.10.0+cu126 already installed
REM   - wheel + ninja:  pip install wheel ninja
REM ================================================================

REM Change to project root no matter where this bat is double-clicked from
cd /d "%~dp0"

echo.
echo ============================================================
echo  Checking prerequisites...
echo ============================================================
python -c "import torch; print('PyTorch:', torch.__version__)" || (echo [ERROR] PyTorch not found. & pause & exit /b 1)
where nvcc || (echo [ERROR] nvcc not found. Ensure CUDA 12.6 Toolkit is on PATH. & pause & exit /b 1)

echo.
echo ============================================================
echo  Step 1/3: Building TGNet CUDA ops  (tgnet_ops)
echo ============================================================
cd extensions\tgnet_ops
python setup.py build_ext --inplace
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] tgnet_ops build FAILED. See output above.
    echo Tip: Open "x64 Native Tools Command Prompt for VS 2026" and re-run.
    pause
    exit /b 1
)
cd ..\..

echo.
echo ============================================================
echo  Step 2/3: Building 3DTeethLand CUDA ops  (teethland_ops)
echo ============================================================
cd extensions\teethland_ops
python setup.py build_ext --inplace
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] teethland_ops build FAILED. See output above.
    echo Tip: Open "x64 Native Tools Command Prompt for VS 2026" and re-run.
    pause
    exit /b 1
)
cd ..\..

echo.
echo ============================================================
echo  Step 3/3: Installing torch-scatter
echo ============================================================
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.10.0+cu126.html
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] Pre-built wheel not found. Building from source (slow)...
    pip install torch-scatter
)

echo.
echo ============================================================
echo  Verifying imports...
echo ============================================================
cd extensions\tgnet_ops
python -c "import sys; sys.path.insert(0,'.'); import tgnet_ops; print('[OK] tgnet_ops')"
cd ..\..
cd extensions\teethland_ops
python -c "import sys; sys.path.insert(0,'.'); import teethland_ops; print('[OK] teethland_ops')"
cd ..\..
python -c "from torch_scatter import scatter; print('[OK] torch_scatter')"

echo.
echo ============================================================
echo  All extensions built successfully!
echo  You can now run:  python run_pipeline.py --help
echo ============================================================
pause
