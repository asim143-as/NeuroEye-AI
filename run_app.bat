@echo off
title MedSight v2 - Dual-Disease AI Medical Image Analysis
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
echo ================================================================
echo   Starting MedSight v2 (Retina + Brain MRI AI)
echo   Open your browser at: http://127.0.0.1:5000
echo ================================================================
python app.py
pause
