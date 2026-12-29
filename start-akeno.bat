@echo off
title Akeno - VTuber AI Assistant
cd /d "%~dp0desktop"
if not exist "node_modules\electron" (
  echo Menginstal Electron untuk pertama kali...
  npm install
)
npm start
