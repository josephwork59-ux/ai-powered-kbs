@echo off
echo ====================================
echo Starting Clip 2 Backend Server
echo ====================================
echo.

cd /d "%~dp0"
call venv\Scripts\activate.bat
echo Virtual environment activated
echo.

echo Starting FastAPI server...
echo Wait for "All RAG engines ready!" message
echo Then press Ctrl+C to stop the server
echo.

python main.py

pause



