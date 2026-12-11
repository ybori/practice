@echo off
rem Windows 用: 準備（初回のみ）とアプリの起動をまとめて行う
chcp 65001 > nul
setlocal
cd /d "%~dp0"

rem 1. Python（3.10 以上）
set "PY="
where py > nul 2>&1 && (py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" > nul 2>&1 && set "PY=py -3")
if not defined PY (
  where python > nul 2>&1 && (python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" > nul 2>&1 && set "PY=python")
)
if not defined PY (
  echo Python 3.10 以上が見つかりません。https://www.python.org/ からインストールしてください。
  pause & exit /b 1
)

rem 2. Ollama
where ollama > nul 2>&1 || (
  echo Ollama が見つかりません。https://ollama.com/ からインストールしてください。
  pause & exit /b 1
)
ollama list > nul 2>&1
if errorlevel 1 (
  echo Ollama を起動します…
  start "" /b ollama serve > nul 2>&1
  timeout /t 5 /nobreak > nul
  ollama list > nul 2>&1 || (
    echo Ollama を起動できませんでした。Ollama アプリを起動してから、もう一度実行してください。
    pause & exit /b 1
  )
)

rem 3. モデル（入っていないものだけ取得）
for %%m in (qwen3-embedding:0.6b embeddinggemma bge-m3) do (
  ollama show %%m > nul 2>&1 || (
    echo モデル %%m を取得します（初回のみ。数百MB〜1GB 程度）…
    ollama pull %%m
  )
)

rem 4. Python の仮想環境とライブラリ（初回のみ時間がかかる）
if not exist ".venv\Scripts\python.exe" (
  echo Python の環境を作ります…
  %PY% -m venv .venv || (pause & exit /b 1)
)
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt || (pause & exit /b 1)

rem 5. 起動
echo アプリを起動します。ブラウザで http://localhost:8501 が開きます（終了は Ctrl+C）。
".venv\Scripts\python.exe" -m streamlit run app.py --browser.gatherUsageStats false
pause