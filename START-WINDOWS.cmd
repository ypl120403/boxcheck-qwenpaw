@echo off
setlocal
pushd "%~dp0"
set "PYEXE="
where python >nul 2>nul
if not errorlevel 1 python -c "import sys;sys.exit(sys.version_info[:2] < (3, 10))" >nul 2>nul
if not errorlevel 1 set "PYEXE=python"
if defined PYEXE goto ready
where py >nul 2>nul
if errorlevel 1 goto nopy
py -3 -c "import sys;sys.exit(sys.version_info[:2] < (3, 10))" >nul 2>nul
if errorlevel 1 goto nopy
set "PYEXE=py -3"
:ready
if /i "%~1"=="--legacy" goto legacy
%PYEXE% -X utf8 boxcheck_review_ui.py --open-browser
if errorlevel 1 goto failed
goto good
:legacy
%PYEXE% -X utf8 run_demo.py
if errorlevel 1 goto failed
start "" "reports\report.html"
:good
popd
exit /b 0
:nopy
chcp 65001 >nul
echo 未找到 Python 3.10+。请安装或启用 Python 后重新双击；未打开旧报告。
goto waitfail
:failed
chcp 65001 >nul
echo 本次运行未完成，请查看上方报错。已有文件不是本次结果。
:waitfail
pause
popd
exit /b 1
