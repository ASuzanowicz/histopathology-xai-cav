@echo off
chcp 65001 > nul
set PYTHONUTF8=1
cd /d "%~dp0"

echo ================================================================================
echo   SYSTEM BADAWCZY XAI (CAV / TCAV) W KLASYFIKACJI HISTOPATOLOGICZNEJ - V4.3
echo   Uniwersytet Zielonogorski - Praca dyplomowa magisterska
echo ================================================================================
echo.

if not exist "run_experiments.py" (
    echo [BLAD] Nie znaleziono pliku run_experiments.py w katalogu:
    echo        %CD%
    pause
    exit /b 1
)

if exist ".venv\Scripts\python.exe" (
    echo [OK] Wykryto lokalne srodowisko wirtualne Pythona: .venv
    echo [START] Uruchamianie interaktywnego przewodnika po eksperymentach...
    echo.
    ".venv\Scripts\python.exe" run_experiments.py
    goto :koniec
)

echo [INFORMACJA] W folderze projektu nie wykryto jeszcze srodowiska .venv.
echo.
echo Mozesz teraz:
echo   [1] Automatycznie utworzyc srodowisko .venv i zainstalowac pakiety z requirements.txt
echo   [2] Uruchomic przewodnik na globalnym interpreterze Python z systemu Windows
echo   [0] Zakonczyc
echo.
set /p WYBOR="Wybierz opcje [1 / 2 / 0, domyslnie 1]: "
if "%WYBOR%"=="" set WYBOR=1

if "%WYBOR%"=="0" exit /b 0

if "%WYBOR%"=="1" (
    echo.
    echo [KROK 1/2] Tworzenie srodowiska wirtualnego .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [BLAD] Nie udalo sie utworzyc .venv. Sprawdz, czy Python 3.11+ jest zainstalowany w systemie.
        pause
        exit /b 1
    )
    echo [KROK 2/2] Instalacja bibliotek z pliku requirements.txt...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [BLAD] Instalacja pakietow zakonczyla sie bledem.
        pause
        exit /b 1
    )
    echo.
    echo [OK] Srodowisko gotowe. Uruchamianie przewodnika...
    ".venv\Scripts\python.exe" run_experiments.py
    goto :koniec
)

if "%WYBOR%"=="2" (
    echo.
    echo [START] Uruchamianie przewodnika na globalnym Pythonie...
    python run_experiments.py
)

:koniec
if errorlevel 1 (
    echo.
    echo [UWAGA] Program zakonczyl dzialanie z kodem bledu. Powyzej widoczny jest opis przyczyny.
    pause
)