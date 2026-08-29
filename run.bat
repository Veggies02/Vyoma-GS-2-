@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

if /i "%~1"=="stop" goto :stop
if /i "%~1"=="down" goto :stop

echo.
echo  ========================================
echo   VYOMA - one-click start
echo  ========================================
echo.

REM ---- Python -------------------------------------------------------------
set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY (
    echo [ERROR] Python 3.11+ is not installed or not on PATH.
    echo         Install from https://www.python.org/downloads/
    echo         Tick "Add python.exe to PATH" during setup.
    goto :fail
)

%PY% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11 or newer is required.
    %PY% --version
    goto :fail
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/6] Creating virtual environment .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :fail
) else (
    echo [1/6] Virtual environment already exists.
)
set "PYTHON=.venv\Scripts\python.exe"

if not exist ".venv\Scripts\uvicorn.exe" (
    echo [2/6] Installing Python packages (first run can take several minutes, torch is large^)...
    "%PYTHON%" -m pip install --upgrade pip
    if errorlevel 1 goto :fail
    "%PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 goto :fail
    "%PYTHON%" -m pip install -e .
    if errorlevel 1 goto :fail
) else (
    echo [2/6] Python packages already installed.
)

REM ---- .env / Neo4j password ----------------------------------------------
if not exist ".env" (
    echo [3/6] Generating .env with a random Neo4j password...
    "%PYTHON%" scripts\init_env.py
    if errorlevel 1 goto :fail
) else (
    echo [3/6] .env already exists.
)

REM ---- Docker: Neo4j + Mosquitto ------------------------------------------
where docker >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker is not installed or not on PATH.
    echo         Install Docker Desktop: https://www.docker.com/products/docker-desktop/
    echo         Then start Docker Desktop and run this file again.
    goto :fail
)

docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker Desktop is installed but not running.
    echo         Open Docker Desktop, wait until it says "Engine running", then run this file again.
    goto :fail
)

echo [4/6] Starting Neo4j (causal graph) and Mosquitto (MQTT) via Docker...
docker compose --env-file .env up -d
if errorlevel 1 (
    echo.
    echo Trying the older docker-compose command...
    docker-compose --env-file .env up -d
    if errorlevel 1 goto :fail
)

echo        Waiting for Neo4j to become healthy (first pull/start can take 1-2 minutes^)...
set /a WAITED=0
:wait_neo4j
for /f "tokens=*" %%S in ('docker inspect --format="{{.State.Health.Status}}" vyoma-neo4j 2^>nul') do set "HEALTH=%%S"
if /i "!HEALTH!"=="healthy" goto :neo4j_ready
set /a WAITED+=1
if !WAITED! GTR 40 (
    echo [ERROR] Neo4j did not become healthy in time.
    echo         Check: docker compose ps
    echo         Logs:  docker logs vyoma-neo4j
    echo.
    echo If you previously started Neo4j with a different password, the old
    echo volume still has it. Wipe it once with:  docker compose down -v
    echo then double-click this file again.
    goto :fail
)
echo        still waiting... (!WAITED!/40^)
timeout /t 5 /nobreak >nul
goto :wait_neo4j

:neo4j_ready
echo        Neo4j is healthy.

echo [5/6] Seeding CASSANDRA causal graph (safe to re-run^)...
"%PYTHON%" scripts\seed_cassandra.py
if errorlevel 1 (
    echo.
    echo Seed failed. If this is an auth error, Neo4j still has an old password
    echo from a previous .env. Fix with:
    echo   docker compose down -v
    echo then run this file again (it will keep the current .env^).
    goto :fail
)

REM ---- Frontend dashboard -------------------------------------------------
echo [6/6] Operator dashboard...
if exist "frontend\dist\index.html" (
    echo        Dashboard already built.
    goto :start_server
)

where npm >nul 2>&1
if errorlevel 1 (
    echo [WARN] Node.js/npm not found, so the dashboard cannot be built.
    echo        The API will still start at http://127.0.0.1:8000/docs
    echo        Install Node LTS from https://nodejs.org/ then run this file again
    echo        to get the operator UI at http://127.0.0.1:8000
    goto :start_server
)

echo        Building dashboard (first run: npm install + build^)...
pushd frontend
if not exist "node_modules\" (
    call npm install
    if errorlevel 1 (
        popd
        echo [WARN] npm install failed. API will start without the dashboard.
        goto :start_server
    )
)
call npm run build
if errorlevel 1 (
    popd
    echo [WARN] npm run build failed. API will start without the dashboard.
    goto :start_server
)
popd

:start_server
echo.
echo  ----------------------------------------
echo   Neo4j browser : http://127.0.0.1:7474
echo   MQTT broker   : localhost:1883
echo   Dashboard     : http://127.0.0.1:8000
echo   API docs      : http://127.0.0.1:8000/docs
echo  ----------------------------------------
echo   Leave this window open. Ctrl+C stops the app.
echo   To stop Docker too:  run.bat stop
echo  ----------------------------------------
echo.

start "" cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8000"

"%PYTHON%" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
echo.
echo Server stopped.
pause
exit /b 0

:stop
echo Stopping Neo4j and Mosquitto...
docker compose down
if errorlevel 1 docker-compose down
echo Done. Python server: close its window or press Ctrl+C there.
pause
exit /b 0

:fail
echo.
pause
exit /b 1
