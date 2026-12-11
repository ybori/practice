#!/usr/bin/env bash
# Mac / Linux 用: 準備（初回のみ）とアプリの起動をまとめて行う
set -euo pipefail
cd "$(dirname "$0")"

MODELS=("qwen3-embedding:0.6b" "embeddinggemma" "bge-m3")

# 1. Python（3.10 以上）
PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 以上が見つかりません。https://www.python.org/ からインストールしてください。"; exit 1
fi

# 2. Ollama
if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama が見つかりません。https://ollama.com/ からインストールしてください。"; exit 1
fi
if ! ollama list >/dev/null 2>&1; then
  echo "Ollama を起動します…"
  (ollama serve >/dev/null 2>&1 &)
  for _ in $(seq 1 30); do ollama list >/dev/null 2>&1 && break; sleep 1; done
  ollama list >/dev/null 2>&1 || { echo "Ollama を起動できませんでした。Ollama アプリを起動してから、もう一度実行してください。"; exit 1; }
fi

# 3. モデル（入っていないものだけ取得）
for m in "${MODELS[@]}"; do
  if ! ollama show "$m" >/dev/null 2>&1; then
    echo "モデル $m を取得します（初回のみ。数百MB〜1GB 程度）…"
    ollama pull "$m"
  fi
done

# 4. Python の仮想環境とライブラリ（初回のみ時間がかかる）
if [ ! -x .venv/bin/python ]; then
  echo "Python の環境を作ります…"
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt

# 5. 起動
echo "アプリを起動します。ブラウザで http://localhost:8501 が開きます（終了は Ctrl+C）。"
exec .venv/bin/python -m streamlit run app.py --browser.gatherUsageStats false "$@"
