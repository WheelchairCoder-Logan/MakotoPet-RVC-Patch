@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   正在启动 RVC 翻唱服务（bridge.py）...
echo   保持此窗口打开，不要关闭！
echo ============================================
echo.
runtime\python.exe bridge.py
pause