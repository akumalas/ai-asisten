@echo off
title Akeno — Telegram Remote Standby
cd /d "%~dp0backend"
echo ======================================================
echo  Akeno Telegram Remote Standby (Headless Backend)
echo  Kirim /aktif dari Telegram untuk memunculkan Akeno!
echo ======================================================
".venv\Scripts\python.exe" -m uvicorn server:app --host 127.0.0.1 --port 8765
pause
