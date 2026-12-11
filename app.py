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
import plotly.graph_objects as go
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


# ---------- 1. 言葉の地図 ----------

VIEWS = ["2D 地図", "3D 地図", "ヒートマップ", "つながり", "バーコード", "意味の物差し"]

VIEW_HELP = {
    "2D 地図": "PCA で2次元に圧縮した地図。手軽だが、元の情報の一部しか表せない。",
    "3D 地図": "PCA で3次元に圧縮。マウスでドラッグすると回転、ホイールで拡大できます。",
    "ヒートマップ": "全ての組み合わせの類似度を色で表示。圧縮していないので、近さが正確です。色が濃いほど似ています。",
    "つながり": "各言葉を、元の次元で最も近い言葉と線で結びます（点の位置は 2D 地図と同じ）。赤い線は別グループ同士のつながり。",
    "バーコード": "ベクトルそのもの（数百〜千個の数字）を色の帯で表示。似た言葉は似た模様になります。",
    "意味の物差し": "自分で決めた2本の軸（例: 果物 ⇔ 乗り物）で並べます。各言葉が軸の両端のどちらに近いかで位置が決まります。",
}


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


def pca(vecs: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """PCA で k 次元に圧縮。k 軸で表せる情報の割合も返す。"""
    centered = vecs - vecs.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:k].T, float((s[:k] ** 2).sum() / (s ** 2).sum())


def base_layout(fig, height: int = 560) -> None:
    fig.update_layout(height=height, legend_title=None, margin=dict(l=10, r=10, t=50, b=10),
                      plot_bgcolor="#f3f6f9")


def words_frame(words, groups) -> pd.DataFrame:
    return pd.DataFrame({"言葉": words, "グループ": groups,
                         "言語": ["英語" if w.isascii() else "日本語" for w in words]})


SYMBOLS = {"日本語": "circle", "英語": "diamond-open"}


def view_2d(name, vecs, words, groups, palette) -> None:
    xy, ratio = pca(vecs, 2)
    df = words_frame(words, groups).assign(x=xy[:, 0], y=xy[:, 1])
    fig = px.scatter(df, x="x", y="y", text="言葉", color="グループ", symbol="言語",
                     symbol_map=SYMBOLS, color_discrete_map=palette, title=name)
    fig.update_traces(textposition="top center", marker_size=11, textfont_size=13)
    base_layout(fig, 600)
    fig.update_xaxes(showticklabels=False, zeroline=False, title=None)
    fig.update_yaxes(showticklabels=False, zeroline=False, title=None)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{vecs.shape[1]} 次元 → 2 次元。表せている情報は約 {ratio:.0%}。")


def view_3d(name, vecs, words, groups, palette) -> None:
    xyz, ratio = pca(vecs, 3)
    df = words_frame(words, groups).assign(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2])
    fig = px.scatter_3d(df, x="x", y="y", z="z", text="言葉", color="グループ", symbol="言語",
                        symbol_map={"日本語": "circle", "英語": "diamond-open"},
                        color_discrete_map=palette, title=name)
    fig.update_traces(marker_size=5, textfont_size=12)
    axis = dict(showticklabels=False, title="", backgroundcolor="#f3f6f9")
    fig.update_layout(scene=dict(xaxis=axis, yaxis=axis, zaxis=axis))
    base_layout(fig, 640)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{vecs.shape[1]} 次元 → 3 次元。表せている情報は約 {ratio:.0%}。")


def view_heatmap(name, vecs, words, groups, palette) -> None:
    sim = vecs @ vecs.T
    off = sim[~np.eye(len(words), dtype=bool)]
    fig = px.imshow(sim, x=words, y=words, color_continuous_scale="Teal",
                    zmin=float(off.min()), zmax=float(off.max()), title=name, aspect="equal")
    fig.update_traces(hovertemplate="%{y} × %{x}<br>類似度 %{z:.3f}<extra></extra>")
    # グループの境目に線を引く
    bounds = [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
    for b in bounds:
        fig.add_hline(y=b - 0.5, line_color="white", line_width=2)
        fig.add_vline(x=b - 0.5, line_color="white", line_width=2)
    fig.update_xaxes(tickangle=-60, side="bottom")
    base_layout(fig, 640)
    fig.update_layout(coloraxis_colorbar=dict(title="類似度"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("白線はグループの境目。対角線（自分自身 = 1.0）は色の範囲から外しています。")


def view_network(name, vecs, words, groups, palette, k: int) -> None:
    xy, _ = pca(vecs, 2)
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -1)
    edges = {tuple(sorted((i, int(j)))) for i in range(len(words)) for j in np.argsort(-sim[i])[:k]}
    fig = go.Figure()
    for same in (True, False):
        xs, ys = [], []
        for i, j in edges:
            if (groups[i] == groups[j]) == same:
                xs += [xy[i, 0], xy[j, 0], None]
                ys += [xy[i, 1], xy[j, 1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip",
                                 line=dict(color="#9aa8b6" if same else "#d24b3a",
                                           width=1.5 if same else 2.5,
                                           dash="solid" if same else "dot"),
                                 name="同じグループ" if same else "別グループ"))
    df = words_frame(words, groups).assign(x=xy[:, 0], y=xy[:, 1])
    for g, sub in df.groupby("グループ", sort=False):
        fig.add_trace(go.Scatter(
            x=sub.x, y=sub.y, mode="markers+text", text=sub["言葉"], name=g,
            textposition="top center", textfont_size=13,
            marker=dict(size=11, color=palette[g],
                        symbol=[SYMBOLS[l] for l in sub["言語"]], line=dict(width=1.5, color=palette[g]))))
    fig.update_layout(title=name)
    fig.update_xaxes(showticklabels=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, zeroline=False)
    base_layout(fig, 600)
    st.plotly_chart(fig, use_container_width=True)
    cross = sum(groups[i] != groups[j] for i, j in edges)
    st.caption(f"線 {len(edges)} 本のうち、別グループ同士は {cross} 本。")


def view_barcode(name, vecs, words, picked, dims) -> None:
    idx = [words.index(w) for w in picked]
    sub = vecs[idx]
    shown = sub[:, :dims]
    lim = float(np.abs(shown).max())
    fig = px.imshow(shown, y=picked, color_continuous_scale="RdBu_r", zmin=-lim, zmax=lim,
                    aspect="auto", title=name)
    fig.update_traces(hovertemplate="%{y} の %{x} 番目: %{z:.3f}<extra></extra>")
    fig.update_xaxes(title=f"次元（全 {vecs.shape[1]} 個のうち先頭 {min(dims, vecs.shape[1])} 個を表示）", showticklabels=False)
    fig.update_layout(coloraxis_showscale=False)
    base_layout(fig, 90 + 55 * len(picked))
    st.plotly_chart(fig, use_container_width=True)
    sim = sub @ sub.T
    pairs = [f"{picked[i]}×{picked[j]} {sim[i, j]:.2f}"
             for i in range(len(picked)) for j in range(i + 1, len(picked))]
    st.caption("赤 = プラス、青 = マイナス。類似度（全次元で計算）: " + " / ".join(pairs))


def view_ruler(name, model, vecs, words, groups, palette, axes) -> None:
    anchors = safe_embed(model, [a for pair in axes for a in pair])
    if anchors is None:
        return
    x = vecs @ anchors[1] - vecs @ anchors[0]
    y = vecs @ anchors[3] - vecs @ anchors[2]
    df = words_frame(words, groups).assign(x=x, y=y)
    fig = px.scatter(df, x="x", y="y", text="言葉", color="グループ", symbol="言語",
                     symbol_map=SYMBOLS, color_discrete_map=palette, title=name)
    fig.update_traces(textposition="top center", marker_size=11, textfont_size=13)
    lim_x, lim_y = np.abs(x).max() * 1.25, np.abs(y).max() * 1.25
    fig.update_xaxes(range=[-lim_x, lim_x], zeroline=True, zerolinecolor="#8899aa",
                     showticklabels=False, title=f"← {axes[0][0]}　　　{axes[0][1]} →")
    fig.update_yaxes(range=[-lim_y, lim_y], zeroline=True, zerolinecolor="#8899aa",
                     showticklabels=False, title=f"← {axes[1][0]}　　　{axes[1][1]} →")
    base_layout(fig, 600)
    st.plotly_chart(fig, use_container_width=True)


def tab_map() -> None:
    st.subheader("1. 言葉の意味を地図にしてみよう")
    st.caption("言葉をベクトル（数百〜千次元の数字の並び）に変換し、いろいろな方法で目に見える形にします。")

    text = st.text_area(
        "言葉（1行に「グループ名: 言葉, 言葉, …」。グループ名は省略できます。英語は ◇ で表示）",
        MAP_PRESET, height=130,
    )
    models = st.multiselect("比べるモデル", list(MODELS), default=list(MODELS)[:2],
                            format_func=MODELS.get, key="map_models")
    view = st.radio("見せ方", VIEWS, horizontal=True)
    st.info(VIEW_HELP[view])

    items = parse_groups(text)
    if len(items) < 3 or not models:
        st.warning("言葉を3つ以上と、モデルを1つ以上選んでください。")
        return
    words = [w for w, _ in items]
    groups = [g for _, g in items]
    palette = {g: GROUP_COLORS[i % len(GROUP_COLORS)] for i, g in enumerate(dict.fromkeys(groups))}

    # 見せ方ごとの追加設定
    if view == "つながり":
        k = st.slider("各言葉から線を引く本数（近い順）", 1, 4, 2)
    elif view == "バーコード":
        default = [w for w in ["りんご", "apple", "バナナ", "自動車"] if w in words] or words[:3]
        picked = st.multiselect("並べる言葉", words, default=default)
        if not picked:
            return
        dims = st.select_slider("表示する次元の数（少ないほど1本が太くなり、模様を比べやすい）",
                                [32, 64, 128, 256, 512, 1024], value=64)
    elif view == "意味の物差し":
        c1, c2, c3, c4 = st.columns(4)
        axes = ((c1.text_input("横軸の左", "果物"), c2.text_input("横軸の右", "乗り物")),
                (c3.text_input("縦軸の下", "旅行"), c4.text_input("縦軸の上", "医療")))

    cols = st.columns(len(models))
    for col, model in zip(cols, models):
        with col, st.spinner(f"{MODELS[model]} で計算中…"):
            vecs = safe_embed(model, words)
            if vecs is None:
                continue
            name = MODELS[model]
            if view == "2D 地図":
                view_2d(name, vecs, words, groups, palette)
            elif view == "3D 地図":
                view_3d(name, vecs, words, groups, palette)
            elif view == "ヒートマップ":
                view_heatmap(name, vecs, words, groups, palette)
            elif view == "つながり":
                view_network(name, vecs, words, groups, palette, k)
            elif view == "バーコード":
                view_barcode(name, vecs, words, picked, dims)
            else:
                view_ruler(name, model, vecs, words, groups, palette, axes)

    with st.expander("見どころ"):
        st.markdown(
            "- 2D 地図は約3割、3D 地図でも4割程度の情報しか表せない。**正確な近さはヒートマップ**で確認\n"
            "- つながりで、apple が「りんご」とつながるか（言語より意味が勝つか）\n"
            "- バーコードで、「りんご」と「apple」の模様は似ているか\n"
            "- 意味の物差しで、軸を「仕事 ⇔ 遊び」などに変えると並びがどう変わるか"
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
