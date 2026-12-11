# Embedding ワークショップ

Ollama で動かす Embedding モデルを使って、AI が言葉の意味をどう捉えているかを目で見て確かめる練習用アプリです。

| タブ | 内容 |
|---|---|
| 1. 言葉の地図 | 言葉をベクトル化し、PCA で2次元に圧縮して散布図に。日本語は ●、英語は ◇。モデルを並べて比較 |
| 2. 意味の近さ | 基準の文と比べたい文のコサイン類似度を横棒グラフで表示。モデルごとの順位も表で比較 |

## 準備

1. [Ollama](https://ollama.com/) をインストール
2. モデルを取得

   ```
   ollama pull qwen3-embedding:0.6b
   ollama pull embeddinggemma
   ollama pull bge-m3
   ```

3. Python のライブラリを入れる（Python 3.10 以上）

   ```
   pip install -r requirements.txt
   ```

## 起動

```
ollama serve          # Ollama アプリが起動していれば不要
streamlit run app.py
```

ブラウザで http://localhost:8501 が開きます。GPU がなくても動きます（メモリ 8GB 以上が目安）。

## おまけ

`similarity.py` はターミナルだけで類似度の表を出す小さなスクリプトです。

```
python similarity.py 犬 猫 自動車 電車
```
