@echo off
chcp 65001 >nul
cd /d "%~dp0"
set RVC_OPEN_BROWSER=1
echo ============================================
echo   正在启动 RVC 网页版翻唱...
echo   保持此窗口打开，不要关闭！
echo ============================================
echo.
echo   服务就绪后会自动打开浏览器（约 45 秒）。
echo   地址：http://127.0.0.1:5050/
echo   若未打开，请手动复制上面地址到浏览器。
echo.
runtime\python.exe bridge.py
pause
