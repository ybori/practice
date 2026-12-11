"""Ollama + qwen3-embedding:0.6b で、言葉同士の近さ（コサイン類似度）を調べる。

使い方:
    python similarity.py 犬 猫 自動車 電車
    python similarity.py            # 引数なしならサンプルの言葉で実行

前提: `ollama serve` が起動していて、`ollama pull qwen3-embedding:0.6b` 済み。
外部ライブラリは使わず、標準ライブラリだけで動く。
"""

import json
import math
import sys
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL = "qwen3-embedding:0.6b"

SAMPLE_WORDS = ["犬", "猫", "子犬", "自動車", "電車", "りんご", "dog", "cat"]


def embed(texts: list[str]) -> list[list[float]]:
    """複数の言葉をまとめてベクトルにする。"""
    body = json.dumps({"model": MODEL, "input": texts}).encode()
    req = urllib.request.Request(
        OLLAMA_URL, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as res:
        return json.load(res)["embeddings"]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def width(s: str) -> int:
    """全角文字を2桁として数えた表示幅。"""
    return sum(2 if ord(c) > 0x2E80 else 1 for c in s)


def pad(s: str, w: int) -> str:
    return s + " " * (w - width(s))


def main() -> None:
    words = sys.argv[1:] or SAMPLE_WORDS
    vecs = embed(words)
    print(f"モデル: {MODEL} / ベクトルの次元数: {len(vecs[0])}\n")

    # 類似度の表
    col = max(8, max(width(w) for w in words) + 2)
    print(pad("", col) + "".join(pad(w, col) for w in words))
    for w, v in zip(words, vecs):
        print(pad(w, col) + "".join(pad(f"{cosine(v, u):.3f}", col) for u in vecs))

    # 似ている順のペア
    pairs = [
        (cosine(vecs[i], vecs[j]), words[i], words[j])
        for i in range(len(words))
        for j in range(i + 1, len(words))
    ]
    pairs.sort(reverse=True)
    print("\n似ているペア（上位5）:")
    for s, a, b in pairs[:5]:
        print(f"  {s:.3f}  {a} - {b}")
    print("似ていないペア（下位3）:")
    for s, a, b in pairs[-3:]:
        print(f"  {s:.3f}  {a} - {b}")


if __name__ == "__main__":
    main()
