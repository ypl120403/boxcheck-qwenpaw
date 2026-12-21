@echo off
setlocal
pushd "%~dp0"
where python >nul 2>nul
if errorlevel 1 goto trypython
python -c "import sys;sys.exit(sys.version_info[:2] < (3, 10))" >nul 2>nul
if errorlevel 1 goto trypython
python -X utf8 run_demo.py
goto after
:trypython
where py >nul 2>nul
if errorlevel 1 goto nopy
py -3 -c "import sys;sys.exit(sys.version_info[:2] < (3, 10))" >nul 2>nul
if errorlevel 1 goto nopy
py -3 -X utf8 run_demo.py
:after
if errorlevel 1 goto fail
start "" "reports\report.html"
popd
exit /b 0
:nopy
echo Python 3.10+ not found. Install Python 3.10+ or use an existing report, if one has already been generated.
goto pausefail
:fail
echo Demo did not finish. See the error above. Existing previews may be from an earlier run.
:pausefail
pause
popd
exit /b 1
