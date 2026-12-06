@echo off
chcp 65001 >nul
cd /d "%~dp0"
set RVC_OPEN_BROWSER=0
echo ============================================
echo   正在启动 RVC 网页版翻唱...
echo   保持此窗口打开，不要关闭！
echo ============================================
echo.
echo   服务真正就绪后会自动跳转到翻唱网页。
echo   地址：http://127.0.0.1:5050/
echo   若未自动打开，请手动复制上面地址到浏览器。
echo.
start "" /min "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command "for($i=0;$i -lt 180;$i++){try{if((Invoke-WebRequest -Uri 'http://127.0.0.1:5050/' -UseBasicParsing -TimeoutSec 2 -Method Head).StatusCode -eq 200){Start-Process 'http://127.0.0.1:5050/';break}}catch{};Start-Sleep -Milliseconds 500}"
runtime\python.exe bridge.py
pause
