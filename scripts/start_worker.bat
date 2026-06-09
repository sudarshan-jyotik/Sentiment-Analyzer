@echo off
REM Day 7 - start_worker.bat
REM Starts the Celery worker on Windows.
REM Run this from the project root: scripts\start_worker.bat

cd /d "%~dp0..\backend"

echo Starting Celery worker...
echo Redis must be running on localhost:6379
echo Press Ctrl+C to stop the worker
echo.

REM --pool=solo is required on Windows — the default multiprocessing
REM pool does not work correctly on Windows with Celery.
celery -A app.core.celery_app worker --loglevel=info --pool=solo

pause
