"""Embedding ワークショップ用アプリ（1. 言葉の地図 / 2. 意味の近さ）

起動:
    ollama serve                      # 別のターミナルで
    streamlit run app.py
"""

import json
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

OLLAMA_URL = "http://localhost:11434"

MODELS = {
    "qwen3-embedding:0.6b": "Qwen3-Embedding-0.6B",
    "embeddinggemma": "EmbeddingGemma",
    "bge-m3": "BGE-M3",
}

GROUP_COLORS = ["#0f8a6c", "#2f7bc4", "#8a5fb0", "#c98a2b", "#c4513b", "#5b6b7a"]

MAP_PRESET = """果物: りんご, みかん, バナナ, 桃, apple, banana
乗り物: 自動車, トラック, バイク, 電車, car, train
医療: 医師, 看護師, 病院, 治療, doctor, hospital
旅行: 旅行, 観光, 温泉, ホテル, travel, hotel"""

SIM_PRESETS = {
    "業務効率化": (
        "業務を効率化したい",
        ["作業時間を短縮したい", "定型業務を自動化したい", "仕事の生産性を高めたい",
         "新しい顧客を獲得したい", "週末に旅行に行きたい"],
    ),
    "反対の意味": (
        "私は猫が好きです",
        ["私は猫が嫌いです", "猫が大好き", "私は犬が好きです", "I like cats", "今日は雨です"],
    ),
    "日本語と英語": (
        "会議の資料を明日までに送ってください",
        ["Please send the meeting materials by tomorrow",
         "明日までにミーティングの資料をください",
         "Please send me a pizza by tomorrow",
         "会議は来週に延期になりました"],
    ),
    "言い換え": (
        "パソコンが動かなくなった",
        ["PCがフリーズした", "端末が起動しない", "コンピューターが故障した",
         "パソコンを新しく買った", "プリンターの紙が切れた"],
    ),
}


# ---------- Embedding ----------

@st.cache_data(show_spinner=False)
def embed(model: str, texts: tuple[str, ...]) -> np.ndarray:
    """Ollama でベクトル化し、長さ1に正規化して返す。"""
    body = json.dumps({"model": model, "input": list(texts)}).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/embed", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as res:
        vecs = np.array(json.load(res)["embeddings"], dtype=float)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def safe_embed(model: str, texts: list[str]) -> np.ndarray | None:
    try:
        return embed(model, tuple(texts))
    except urllib.error.HTTPError as e:
        st.error(f"{MODELS[model]} を使えません（{e.code}）。`ollama pull {model}` を実行してください。")
    except urllib.error.URLError:
        st.error("Ollama に接続できません。別のターミナルで `ollama serve` を起動してください。")
    return None


def pca_2d(vecs: np.ndarray) -> tuple[np.ndarray, float]:
    """PCA で2次元に圧縮。2軸で説明できる情報の割合も返す。"""
    centered = vecs - vecs.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    ratio = float((s[:2] ** 2).sum() / (s ** 2).sum())
    return centered @ vt[:2].T, ratio


# ---------- 1. 言葉の地図 ----------

def parse_groups(text: str) -> list[tuple[str, str]]:
    """「グループ: 言葉, 言葉」の行を (言葉, グループ) のリストにする。"""
    items: list[tuple[str, str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        group, _, words = line.partition(":") if ":" in line else ("", "", line)
        for w in words.replace("、", ",").split(","):
            if w.strip():
                items.append((w.strip(), group.strip() or "その他"))
    seen: set[str] = set()
    return [(w, g) for w, g in items if not (w in seen or seen.add(w))]


def tab_map() -> None:
    st.subheader("1. 言葉の意味を地図にしてみよう")
    st.caption("言葉をベクトル（数百〜千次元）に変換し、PCA で2次元に圧縮して並べます。意味が近い言葉ほど近くに集まります。")

    text = st.text_area(
        "言葉（1行に「グループ名: 言葉, 言葉, …」。グループ名は省略できます。英語は ◇ で表示）",
        MAP_PRESET, height=150,
    )
    models = st.multiselect("比べるモデル", list(MODELS), default=list(MODELS)[:2],
                            format_func=MODELS.get, key="map_models")
    items = parse_groups(text)
    if len(items) < 3 or not models:
        st.info("言葉を3つ以上と、モデルを1つ以上選んでください。")
        return

    words = [w for w, _ in items]
    groups = [g for _, g in items]
    palette = {g: GROUP_COLORS[i % len(GROUP_COLORS)] for i, g in enumerate(dict.fromkeys(groups))}

    cols = st.columns(len(models))
    for col, model in zip(cols, models):
        with col, st.spinner(f"{MODELS[model]} で計算中…"):
            vecs = safe_embed(model, words)
            if vecs is None:
                continue
            xy, ratio = pca_2d(vecs)
            df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "言葉": words, "グループ": groups,
                               "言語": [("英語" if w.isascii() else "日本語") for w in words]})
            fig = px.scatter(df, x="x", y="y", text="言葉", color="グループ", symbol="言語",
                             symbol_map={"日本語": "circle", "英語": "diamond-open"},
                             color_discrete_map=palette, title=MODELS[model])
            fig.update_traces(textposition="top center", marker_size=11, textfont_size=13)
            fig.update_layout(height=600, xaxis_title=None, yaxis_title=None,
                              legend_title=None, margin=dict(l=10, r=10, t=50, b=10),
                              plot_bgcolor="#f3f6f9")
            fig.update_xaxes(showticklabels=False, zeroline=False)
            fig.update_yaxes(showticklabels=False, zeroline=False)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"ベクトルの次元数 {vecs.shape[1]} → 2次元。2軸で表せている情報は全体の約 {ratio:.0%}。")

    with st.expander("見どころ"):
        st.markdown(
            "- 同じグループの言葉はまとまっているか\n"
            "- 英語の apple は日本語の「りんご」の近くに来るか、それとも英語どうしで集まるか\n"
            "- モデルによって配置がどう違うか（2次元に縮めているので、地図は目安です。正確な近さは「2. 意味の近さ」で確認）"
        )


# ---------- 2. 意味の近さ ----------

def tab_similarity() -> None:
    st.subheader("2. 言葉の意味の近さを測ってみよう")
    st.caption("基準の文と比べたい文をベクトルにして、コサイン類似度（1に近いほど意味が近い）を計算します。")

    preset = st.radio("サンプル", list(SIM_PRESETS), horizontal=True)
    base_default, cands_default = SIM_PRESETS[preset]
    base = st.text_input("基準の文", base_default, key=f"base_{preset}")
    cands_text = st.text_area("比べたい文（1行に1つ）", "\n".join(cands_default),
                              height=150, key=f"cands_{preset}")
    models = st.multiselect("比べるモデル", list(MODELS), default=list(MODELS),
                            format_func=MODELS.get, key="sim_models")
    cands = [c.strip() for c in cands_text.splitlines() if c.strip()]
    if not base.strip() or not cands or not models:
        st.info("基準の文、比べたい文、モデルを入力・選択してください。")
        return

    rows = []
    for model in models:
        with st.spinner(f"{MODELS[model]} で計算中…"):
            vecs = safe_embed(model, [base] + cands)
        if vecs is None:
            continue
        for c, s in zip(cands, vecs[1:] @ vecs[0]):
            rows.append({"文": c, "モデル": MODELS[model], "類似度": float(s)})
    if not rows:
        return
    df = pd.DataFrame(rows)

    st.markdown(f"#### 基準：{base}")
    cols = st.columns(len(df["モデル"].unique()))
    for col, (name, sub) in zip(cols, df.groupby("モデル", sort=False)):
        sub = sub.sort_values("類似度")
        fig = px.bar(sub, x="類似度", y="文", orientation="h", text="類似度", title=name,
                     color_discrete_sequence=["#0f7c80"])
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_layout(height=80 + 55 * len(sub), xaxis_range=[0, 1.1],
                          yaxis_title=None, xaxis_title=None,
                          margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="#f3f6f9")
        col.plotly_chart(fig, use_container_width=True)

    table = df.pivot(index="文", columns="モデル", values="類似度").loc[cands, list(df["モデル"].unique())]
    st.markdown("##### モデルごとの比較（順位）")
    st.dataframe(table.rank(ascending=False).astype(int).astype(str) + " 位（"
                 + table.round(3).astype(str) + "）", use_container_width=True)

    with st.expander("見どころ"):
        st.markdown(
            "- 類似度の**数字の大きさはモデルごとにクセがある**（関係ない文でも 0.5 前後になるモデルもある）。比べるときは数字より**順位**を見る\n"
            "- 「好き」と「嫌い」は反対の意味なのに、類似度は高く出やすい（話題が同じだから）\n"
            "- 日本語と英語で同じ意味の文が、どのくらい近く出るか"
        )


# ---------- 画面 ----------

st.set_page_config(page_title="Embedding ワークショップ", layout="wide")
st.title("Embedding モデルを触ってみよう！")
st.caption("AI はどのように情報の意味を捉えているのか？　モデルは Ollama 上で動かしています。")

t1, t2 = st.tabs(["1. 言葉の地図", "2. 意味の近さ"])
with t1:
    tab_map()
with t2:
    tab_similarity()
