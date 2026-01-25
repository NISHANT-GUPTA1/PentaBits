@echo off
REM Embryo Classifier Web App Launcher
REM ===================================

echo.
echo ========================================
echo    Embryo Viability AI Predictor
echo ========================================
echo.

REM Activate virtual environment
echo [1/3] Activating virtual environment...
call venv\Scripts\activate.bat

REM Install dependencies
echo.
echo [2/3] Checking dependencies...
pip install -q -r requirements_app.txt

REM Run Streamlit app
echo.
echo [3/3] Starting web app...
echo.
echo ========================================
echo  App will open in your browser
echo  Press Ctrl+C to stop the server
echo ========================================
echo.

streamlit run app.py

pause
