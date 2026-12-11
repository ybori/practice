"""Embedding ワークショップ用アプリ（1. 言葉の地図 / 2. 意味の近さ / 3. AI 検索）

起動:
    ollama serve                      # 別のターミナルで（Ollama アプリが起動していれば不要）
    streamlit run app.py

Ollama が別の場所で動いているときは、環境変数 OLLAMA_HOST で指定できます。
    OLLAMA_HOST=http://192.168.0.10:11434 streamlit run app.py
"""

import json
import os
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

def ollama_url() -> str:
    """OLLAMA_HOST（Ollama 本体と同じ環境変数）から接続先を作る。

    "0.0.0.0" や "0.0.0.0:11434" のような「待ち受け用」の値でも、手元の Ollama につながるようにする。
    """
    from urllib.parse import urlsplit
    raw = os.environ.get("OLLAMA_HOST", "").strip() or "localhost:11434"
    parts = urlsplit(raw if "://" in raw else "http://" + raw)
    host = parts.hostname or "localhost"
    if host in ("0.0.0.0", "::"):
        host = "localhost"
    return f"{parts.scheme or 'http'}://{host}:{parts.port or 11434}"


OLLAMA_URL = ollama_url()

MODELS = {
    "qwen3-embedding:0.6b": "Qwen3-Embedding-0.6B",
    "embeddinggemma": "EmbeddingGemma",
    "bge-m3": "BGE-M3",
}
MODEL_COLORS = {"Qwen3-Embedding-0.6B": "#0f7c80", "EmbeddingGemma": "#d0702c", "BGE-M3": "#6b5bb5"}

GROUP_COLORS = ["#0f8a6c", "#2f7bc4", "#8a5fb0", "#c98a2b", "#c4513b",
                "#3a9fb0", "#b0558f", "#6d8b2f", "#5b6b7a", "#a3772f"]
SYMBOLS = {"日本語": "circle", "英語": "diamond-open"}
# 半透明のグレーにして、ライト／ダークどちらのテーマでも文字が読めるようにする
BG = "rgba(128, 144, 160, 0.10)"
GRID = "rgba(128, 144, 160, 0.35)"


# ======================================================================
# Ollama
# ======================================================================

# メモリの少ない PC（8GB など）でも固まらないよう、Ollama に載せるモデルは常に1つだけにする。
# 別のモデルに切り替える前に前のモデルを降ろし、使い終わったモデルも KEEP_ALIVE 後に降ろす。
KEEP_ALIVE = os.environ.get("EMBED_KEEP_ALIVE", "1m")
BATCH = 16  # 1回に送る文の数（多すぎるとメモリを一気に使う）
# 1つの文の最大トークン数。Qwen3 は既定のままだと約 2.4GB 使うが、512 にすると約 1GB で済む。
# ワークショップの文はどれも短いので十分（これより長い文は末尾が切り捨てられる）。
NUM_CTX = int(os.environ.get("EMBED_NUM_CTX", "512"))


@st.cache_resource
def _ollama_slot() -> dict:
    """全セッションで共有する「今載っているモデル」と、同時に1つしか動かさないための鍵。"""
    import threading
    return {"lock": threading.Lock(), "loaded": None}


def _post_embed(model: str, texts: list[str], keep_alive) -> list:
    body = json.dumps({"model": model, "input": texts, "keep_alive": keep_alive,
                       "options": {"num_ctx": NUM_CTX}}).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/embed", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as res:
        return json.load(res)["embeddings"]


@st.cache_data(show_spinner=False)
def embed(model: str, texts: tuple[str, ...]) -> np.ndarray:
    """Ollama でベクトル化し、長さ1に正規化して返す（内積 = コサイン類似度になる）。"""
    slot = _ollama_slot()
    with slot["lock"]:
        prev = slot["loaded"]
        if prev and prev != model:
            try:
                _post_embed(prev, [], 0)  # 前のモデルをメモリから降ろす
            except Exception:
                pass
        slot["loaded"] = model
        out = []
        for i in range(0, len(texts), BATCH):
            out += _post_embed(model, list(texts[i:i + BATCH]), KEEP_ALIVE)
    vecs = np.array(out, dtype=float)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def safe_embed(model: str, texts: list[str]) -> np.ndarray | None:
    try:
        return embed(model, tuple(texts))
    except urllib.error.HTTPError as e:
        st.error(f"{MODELS.get(model, model)} を使えません（{e.code}）。"
                 f"ターミナルで `ollama pull {model}` を実行してください。")
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        st.error(f"Ollama（{OLLAMA_URL}）に接続できません。`ollama serve` を起動してください。")
    return None


@st.cache_data(ttl=10, show_spinner=False)
def installed_models() -> set[str] | None:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as res:
            names = {m["name"] for m in json.load(res)["models"]}
    except Exception:
        return None
    return names | {n.removesuffix(":latest") for n in names}


def sidebar() -> None:
    with st.sidebar:
        st.markdown("### Ollama の状態")
        names = installed_models()
        if names is None:
            st.error(f"接続できません\n\n`ollama serve` を起動してください（{OLLAMA_URL}）")
            return
        st.success(f"接続中（{OLLAMA_URL}）")
        for model, label in MODELS.items():
            if model in names:
                st.markdown(f"✅ {label}")
            else:
                st.markdown(f"⬜ {label}  \n`ollama pull {model}`")
        st.divider()
        st.caption("入力した言葉は手元の Ollama だけで処理され、外部には送られません。")


# ======================================================================
# 共通の部品
# ======================================================================

def pca(vecs: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """PCA で k 次元に圧縮。k 軸で表せる情報の割合も返す。"""
    centered = vecs - vecs.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(k, vt.shape[0])
    xy = centered @ vt[:k].T
    if xy.shape[1] < 2:
        xy = np.hstack([xy, np.zeros((len(xy), 2 - xy.shape[1]))])
    return xy, float((s[:k] ** 2).sum() / max((s ** 2).sum(), 1e-12))


def style(fig, height: int = 560, hide_axes: bool = False) -> None:
    fig.update_layout(height=height, legend_title=None, margin=dict(l=10, r=10, t=50, b=10),
                      plot_bgcolor=BG)
    if hide_axes:
        fig.update_xaxes(showticklabels=False, zeroline=False, title=None)
        fig.update_yaxes(showticklabels=False, zeroline=False, title=None)


def language(text: str) -> str:
    return "英語" if text.isascii() else "日本語"


def short(text: str, n: int = 14) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def model_columns(models: list[str]):
    return zip(st.columns(len(models)), models)


# ======================================================================
# 1. 言葉の地図
# ======================================================================

MAP_PRESETS = {
    "4つのグループ": {
        "words": "果物: りんご, みかん, バナナ, 桃, apple, banana\n"
                 "乗り物: 自動車, トラック, バイク, 電車, car, train\n"
                 "医療: 医師, 看護師, 病院, 治療, doctor, hospital\n"
                 "旅行: 旅行, 観光, 温泉, ホテル, travel, hotel",
        "axes": (("果物", "乗り物"), ("旅行", "医療")),
        "barcode": ["りんご", "apple", "バナナ", "自動車"],
    },
    "日本語と英語": {
        "words": "犬: 犬, dog\n猫: 猫, cat\n水: 水, water\n本: 本, book\n"
                 "学校: 学校, school\n空: 空, sky\n音楽: 音楽, music\nお金: お金, money",
        "axes": (("動物", "物"), ("自然", "人の暮らし")),
        "barcode": ["犬", "dog", "猫", "cat"],
    },
    "仕事の言葉": {
        "words": "会議: 会議, 打ち合わせ, ミーティング, 議事録, アジェンダ\n"
                 "お金: 請求書, 見積書, 領収書, 経費, 予算\n"
                 "人事: 採用, 面接, 研修, 人事評価, 異動\n"
                 "IT: パスワード, ログイン, サーバー, ネットワーク, バックアップ",
        "axes": (("お金", "人"), ("話し合い", "コンピューター")),
        "barcode": ["会議", "ミーティング", "請求書"],
    },
    "気持ち": {
        "words": "うれしい: 嬉しい, 楽しい, 幸せ, わくわく, happy\n"
                 "かなしい: 悲しい, 寂しい, つらい, 落ち込む, sad\n"
                 "いかり: 怒り, 腹が立つ, イライラ, むかつく, angry\n"
                 "おそれ: 怖い, 不安, 心配, ドキドキ, scared",
        "axes": (("悲しい", "嬉しい"), ("落ち着いている", "興奮している")),
        "barcode": ["嬉しい", "happy", "悲しい"],
    },
}

VIEWS = ["2D 地図", "3D 地図", "ヒートマップ", "つながり", "バーコード", "意味の物差し"]

VIEW_HELP = {
    "2D 地図": "PCA で2次元に圧縮した地図。手軽だが、元の情報の一部しか表せない（下に割合を表示）。",
    "3D 地図": "PCA で3次元に圧縮。マウスでドラッグすると回転、ホイールで拡大できます。",
    "ヒートマップ": "全ての組み合わせの類似度を色で表示。圧縮していないので、近さが正確です。色が濃いほど似ています。",
    "つながり": "各言葉を、元の次元で最も近い言葉と線で結びます（点の位置は 2D 地図と同じ）。赤い点線は別グループ同士のつながり。",
    "バーコード": "ベクトルそのもの（数百〜千個の数字）を色の帯で表示。似た言葉は似た模様になります。",
    "意味の物差し": "自分で決めた2本の軸で並べます。各言葉が軸の両端のどちらに近いかで位置が決まります。",
}


def parse_groups(text: str) -> list[tuple[str, str]]:
    """「グループ: 言葉, 言葉」の行を (言葉, グループ) のリストにする。重複は除く。"""
    items: list[tuple[str, str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        line = line.replace("：", ":")
        group, _, words = line.partition(":") if ":" in line else ("", "", line)
        for w in words.replace("、", ",").replace("，", ",").split(","):
            if w.strip():
                items.append((w.strip(), group.strip() or "その他"))
    seen: set[str] = set()
    return [(w, g) for w, g in items if not (w in seen or seen.add(w))]


def words_frame(words, groups) -> pd.DataFrame:
    return pd.DataFrame({"言葉": words, "グループ": groups, "言語": [language(w) for w in words]})


def map_2d(name, vecs, words, groups, palette) -> None:
    xy, ratio = pca(vecs, 2)
    df = words_frame(words, groups).assign(x=xy[:, 0], y=xy[:, 1])
    fig = px.scatter(df, x="x", y="y", text="言葉", color="グループ", symbol="言語",
                     symbol_map=SYMBOLS, color_discrete_map=palette, title=name,
                     hover_data={"x": False, "y": False})
    fig.update_traces(textposition="top center", marker_size=11, textfont_size=13)
    style(fig, 600, hide_axes=True)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{vecs.shape[1]} 次元 → 2 次元。表せている情報は約 {ratio:.0%}。")


def map_3d(name, vecs, words, groups, palette) -> None:
    xyz, ratio = pca(vecs, 3)
    if xyz.shape[1] < 3:
        xyz = np.hstack([xyz, np.zeros((len(xyz), 1))])
    df = words_frame(words, groups).assign(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2])
    fig = px.scatter_3d(df, x="x", y="y", z="z", text="言葉", color="グループ", symbol="言語",
                        symbol_map=SYMBOLS, color_discrete_map=palette, title=name,
                        hover_data={"x": False, "y": False, "z": False})
    fig.update_traces(marker_size=5, textfont_size=12)
    axis = dict(showticklabels=False, title="", backgroundcolor=BG)
    fig.update_layout(scene=dict(xaxis=axis, yaxis=axis, zaxis=axis))
    style(fig, 640)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{vecs.shape[1]} 次元 → 3 次元。表せている情報は約 {ratio:.0%}。")


def map_heatmap(name, vecs, words, groups) -> None:
    sim = vecs @ vecs.T
    off = sim[~np.eye(len(words), dtype=bool)]
    fig = px.imshow(sim, x=words, y=words, color_continuous_scale="Teal",
                    zmin=float(off.min()), zmax=float(off.max()), title=name, aspect="equal",
                    text_auto=".2f" if len(words) <= 12 else False)
    fig.update_traces(hovertemplate="%{y} × %{x}<br>類似度 %{z:.3f}<extra></extra>")
    for b in (i for i in range(1, len(groups)) if groups[i] != groups[i - 1]):
        fig.add_hline(y=b - 0.5, line_color="white", line_width=2)
        fig.add_vline(x=b - 0.5, line_color="white", line_width=2)
    fig.update_xaxes(tickangle=-60)
    style(fig, 640)
    fig.update_layout(coloraxis_colorbar=dict(title="類似度"))
    st.plotly_chart(fig, width="stretch")
    inside = [sim[i, j] for i in range(len(words)) for j in range(i + 1, len(words)) if groups[i] == groups[j]]
    outside = [sim[i, j] for i in range(len(words)) for j in range(i + 1, len(words)) if groups[i] != groups[j]]
    if inside and outside:
        st.caption(f"同じグループ内の平均 {np.mean(inside):.2f} ／ 別グループとの平均 {np.mean(outside):.2f}"
                   f"（差 {np.mean(inside) - np.mean(outside):.2f}。差が大きいほど、グループをはっきり区別できている）")


def map_network(name, vecs, words, groups, palette, k: int) -> None:
    xy, _ = pca(vecs, 2)
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -np.inf)
    k = min(k, len(words) - 1)
    edges = {tuple(sorted((i, int(j)))) for i in range(len(words)) for j in np.argsort(-sim[i])[:k]}
    fig = go.Figure()
    for same in (True, False):
        xs, ys = [], []
        for i, j in edges:
            if (groups[i] == groups[j]) == same:
                xs += [xy[i, 0], xy[j, 0], None]
                ys += [xy[i, 1], xy[j, 1], None]
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", hoverinfo="skip",
                line=dict(color="#9aa8b6" if same else "#d24b3a", width=1.5 if same else 2.5,
                          dash="solid" if same else "dot"),
                name="同じグループ" if same else "別グループ"))
    df = words_frame(words, groups).assign(x=xy[:, 0], y=xy[:, 1])
    for g, sub in df.groupby("グループ", sort=False):
        fig.add_trace(go.Scatter(
            x=sub.x, y=sub.y, mode="markers+text", text=sub["言葉"], name=g,
            textposition="top center", textfont_size=13, hovertemplate="%{text}<extra></extra>",
            marker=dict(size=11, color=palette[g], symbol=[SYMBOLS[l] for l in sub["言語"]],
                        line=dict(width=1.5, color=palette[g]))))
    fig.update_layout(title=name)
    style(fig, 600, hide_axes=True)
    st.plotly_chart(fig, width="stretch")
    cross = [f"{words[i]}–{words[j]}" for i, j in sorted(edges) if groups[i] != groups[j]]
    st.caption(f"線 {len(edges)} 本のうち、別グループ同士は {len(cross)} 本"
               + (f"（{'、'.join(cross[:6])}{' …' if len(cross) > 6 else ''}）" if cross else "") + "。")


def map_barcode(name, vecs, words, picked, dims) -> None:
    idx = [words.index(w) for w in picked]
    sub = vecs[idx]
    shown = sub[:, :dims]
    lim = float(np.abs(shown).max())
    fig = px.imshow(shown, y=picked, color_continuous_scale="RdBu_r", zmin=-lim, zmax=lim,
                    aspect="auto", title=name)
    fig.update_traces(hovertemplate="%{y} の %{x} 番目: %{z:.3f}<extra></extra>")
    fig.update_xaxes(title=f"次元（全 {vecs.shape[1]} 個のうち先頭 {min(dims, vecs.shape[1])} 個）",
                     showticklabels=False)
    fig.update_layout(coloraxis_showscale=False)
    style(fig, 90 + 55 * len(picked))
    st.plotly_chart(fig, width="stretch")
    sim = sub @ sub.T
    pairs = [f"{picked[i]}×{picked[j]} {sim[i, j]:.2f}"
             for i in range(len(picked)) for j in range(i + 1, len(picked))]
    st.caption("赤 = プラス、青 = マイナス。類似度（全次元で計算）: " + " ／ ".join(pairs))


def map_ruler(name, model, vecs, words, groups, palette, axes) -> None:
    anchors = safe_embed(model, [a for pair in axes for a in pair])
    if anchors is None:
        return
    x = vecs @ anchors[1] - vecs @ anchors[0]
    y = vecs @ anchors[3] - vecs @ anchors[2]
    df = words_frame(words, groups).assign(x=x, y=y)
    fig = px.scatter(df, x="x", y="y", text="言葉", color="グループ", symbol="言語",
                     symbol_map=SYMBOLS, color_discrete_map=palette, title=name,
                     hover_data={"x": ":.3f", "y": ":.3f"})
    fig.update_traces(textposition="top center", marker_size=11, textfont_size=13)
    lim_x, lim_y = max(np.abs(x).max(), 1e-3) * 1.25, max(np.abs(y).max(), 1e-3) * 1.25
    style(fig, 600)
    fig.update_xaxes(range=[-lim_x, lim_x], zeroline=True, zerolinecolor="#8899aa",
                     showticklabels=False, title=f"← {axes[0][0]}　　　{axes[0][1]} →")
    fig.update_yaxes(range=[-lim_y, lim_y], zeroline=True, zerolinecolor="#8899aa",
                     showticklabels=False, title=f"← {axes[1][0]}　　　{axes[1][1]} →")
    st.plotly_chart(fig, width="stretch")


def tab_map() -> None:
    st.subheader("1. 言葉の意味を地図にしてみよう")
    st.caption("言葉をベクトル（数百〜千次元の数字の並び）に変換し、いろいろな方法で目に見える形にします。")

    preset_name = st.radio("サンプル", list(MAP_PRESETS), horizontal=True, key="map_preset")
    preset = MAP_PRESETS[preset_name]
    text = st.text_area(
        "言葉（1行に「グループ名: 言葉, 言葉, …」。グループ名は省略できます。英語は ◇、日本語は ● で表示）",
        preset["words"], height=130, key=f"map_words_{preset_name}",
    )
    models = st.multiselect("比べるモデル", list(MODELS), default=list(MODELS)[:2],
                            format_func=MODELS.get, key="map_models")
    view = st.radio("見せ方", VIEWS, horizontal=True, key="map_view")
    st.info(VIEW_HELP[view])

    items = parse_groups(text)
    if len(items) < 3 or not models:
        st.warning("言葉を3つ以上と、モデルを1つ以上選んでください。")
        return
    if len(items) > 80:
        st.warning("言葉が多すぎると見づらいので、先頭の80語だけ使います。")
        items = items[:80]
    words = [w for w, _ in items]
    groups = [g for _, g in items]
    palette = {g: GROUP_COLORS[i % len(GROUP_COLORS)] for i, g in enumerate(dict.fromkeys(groups))}

    if view == "つながり":
        k = st.slider("各言葉から線を引く本数（近い順）", 1, 4, 2)
    elif view == "バーコード":
        default = [w for w in preset["barcode"] if w in words] or words[:3]
        picked = st.multiselect("並べる言葉", words, default=default, key=f"bar_{preset_name}")
        dims = st.select_slider("表示する次元の数（少ないほど1本が太くなり、模様を比べやすい）",
                                [32, 64, 128, 256, 512, 1024], value=64)
        if not picked:
            st.warning("並べる言葉を選んでください。")
            return
    elif view == "意味の物差し":
        (l, r), (b, t) = preset["axes"]
        c1, c2, c3, c4 = st.columns(4)
        axes = ((c1.text_input("横軸の左", l, key=f"ax1_{preset_name}"),
                 c2.text_input("横軸の右", r, key=f"ax2_{preset_name}")),
                (c3.text_input("縦軸の下", b, key=f"ax3_{preset_name}"),
                 c4.text_input("縦軸の上", t, key=f"ax4_{preset_name}")))
        if not all(a.strip() for pair in axes for a in pair):
            st.warning("軸の両端の言葉をすべて入力してください。")
            return

    for col, model in model_columns(models):
        with col, st.spinner(f"{MODELS[model]} で計算中…"):
            vecs = safe_embed(model, words)
            if vecs is None:
                continue
            name = MODELS[model]
            if view == "2D 地図":
                map_2d(name, vecs, words, groups, palette)
            elif view == "3D 地図":
                map_3d(name, vecs, words, groups, palette)
            elif view == "ヒートマップ":
                map_heatmap(name, vecs, words, groups)
            elif view == "つながり":
                map_network(name, vecs, words, groups, palette, k)
            elif view == "バーコード":
                map_barcode(name, vecs, words, picked, dims)
            else:
                map_ruler(name, model, vecs, words, groups, palette, axes)

    with st.expander("見どころ"):
        st.markdown(
            "- 2D 地図は約3割、3D 地図でも4割程度の情報しか表せない。**正確な近さはヒートマップ**で確認\n"
            "- 2D 地図で混ざって見えたグループが、ヒートマップやつながりでは分かれていることがある（圧縮による見かけ）\n"
            "- 英語の言葉（◇）が、同じ意味の日本語（●）とつながるか。言語より意味でまとまるか\n"
            "- バーコードで、「りんご」と「apple」のように同じ意味の言葉の模様は似ているか\n"
            "- 意味の物差しで、軸を自分の業務の言葉に変えると並びがどう変わるか\n"
            "- モデルによって、まとまり方がどう違うか"
        )


# ======================================================================
# 2. 意味の近さ
# ======================================================================

SIM_PRESETS = {
    "業務効率化": (
        "業務を効率化したい",
        ["作業時間を短縮したい", "定型業務を自動化したい", "仕事の生産性を高めたい",
         "新しい顧客を獲得したい", "週末に旅行に行きたい"],
    ),
    "同じ意味・違う表現": (
        "パソコンが動かなくなった",
        ["PCがフリーズした", "端末が起動しない", "コンピューターが故障した",
         "パソコンを新しく買った", "プリンターの紙が切れた"],
    ),
    "日本語と英語": (
        "会議の資料を明日までに送ってください",
        ["Please send the meeting materials by tomorrow",
         "明日までにミーティングの資料をください",
         "Please send me a pizza by tomorrow",
         "会議は来週に延期になりました"],
    ),
    "反対の意味": (
        "私は猫が好きです",
        ["私は猫が嫌いです", "猫が大好き", "私は犬が好きです", "I like cats", "今日は雨です"],
    ),
}

SIM_VIEWS = ["棒グラフ", "的（まと）", "モデルのクセ", "順位の入れ替わり", "ヒートマップ"]

SIM_HELP = {
    "棒グラフ": "基準の文との類似度を、モデルごとに長い順に並べます。",
    "モデルのクセ": "全モデルの類似度を1本の目盛りに並べます。モデルによって、数字が全体に高め・低めといったクセが見えます。",
    "順位の入れ替わり": "モデルごとの順位を線で結びます。線が交差するところは、モデルによって判断が分かれた文です。",
    "的（まと）": "基準の文（★）を中心に置き、似ている文ほど中心の近くに置きます。中心からの距離 = 1 − 類似度。",
    "ヒートマップ": "基準の文も含めた、すべての文同士の類似度を表にして色で表示します。",
}


def cosine_explainer() -> None:
    with st.expander("コサイン類似度とは？（図解）"):
        c1, c2 = st.columns([1, 1])
        with c1:
            fig = go.Figure()
            examples = [("犬", 30, "#0f8a6c"), ("猫", 42, "#0f8a6c"), ("自動車", 105, "#c4513b")]
            for label, deg, color in examples:
                x, y = np.cos(np.radians(deg)), np.sin(np.radians(deg))
                fig.add_annotation(x=x, y=y, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
                                   showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=2.5,
                                   arrowcolor=color)
                fig.add_annotation(x=x * 1.15, y=y * 1.15, text=f"<b>{label}</b>", showarrow=False,
                                   font=dict(size=16, color=color))
            t = np.radians(np.linspace(30, 42, 20))
            fig.add_trace(go.Scatter(x=0.35 * np.cos(t), y=0.35 * np.sin(t), mode="lines",
                                     line=dict(color="#0f8a6c"), hoverinfo="skip"))
            t = np.radians(np.linspace(30, 105, 40))
            fig.add_trace(go.Scatter(x=0.2 * np.cos(t), y=0.2 * np.sin(t), mode="lines",
                                     line=dict(color="#c4513b", dash="dot"), hoverinfo="skip"))
            fig.update_layout(showlegend=False, height=320, plot_bgcolor=BG,
                              margin=dict(l=10, r=10, t=10, b=10),
                              xaxis=dict(range=[-0.5, 1.3], visible=False),
                              yaxis=dict(range=[-0.1, 1.3], visible=False, scaleanchor="x"))
            st.plotly_chart(fig, width="stretch")
            st.caption("図はイメージです（本当は数百〜千次元）。")
        with c2:
            st.markdown(
                "言葉や文は、**向きを持った矢印**（ベクトル）に変換されます。\n\n"
                "- 矢印の**向きが近い**ほど意味が近い（犬と猫）\n"
                "- 向きが離れるほど意味が遠い（犬と自動車）\n\n"
                "コサイン類似度は、2本の矢印の**角度**を数字にしたものです。\n\n"
                "| 角度 | 類似度 |\n|---|---|\n| 同じ向き（0°） | 1.0 |\n| 直角（90°） | 0.0 |\n| 反対（180°） | −1.0 |\n\n"
                "実際のモデルでは、関係ない文どうしでも 0.4〜0.6 くらいになることが多いので、"
                "**数字の大きさより順位**で比べるのがコツです。"
            )


def sim_bars(df: pd.DataFrame, models: list[str]) -> None:
    for col, name in zip(st.columns(len(models)), models):
        sub = df[df["モデル"] == name].sort_values("類似度")
        fig = px.bar(sub, x="類似度", y="文", orientation="h", text="類似度", title=name,
                     color_discrete_sequence=[MODEL_COLORS.get(name, "#0f7c80")])
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_yaxes(ticktext=[short(s, 18) for s in sub["文"]], tickvals=sub["文"])
        style(fig, 80 + 55 * len(sub))
        fig.update_layout(xaxis_range=[0, 1.12], yaxis_title=None, xaxis_title=None)
        col.plotly_chart(fig, width="stretch")


def sim_strip(df: pd.DataFrame, cands: list[str]) -> None:
    fig = go.Figure()
    for c in cands:
        sub = df[df["文"] == c]
        fig.add_trace(go.Scatter(x=sub["類似度"], y=[short(c, 22)] * len(sub), mode="lines",
                                 line=dict(color="#c9d3dd", width=6), hoverinfo="skip",
                                 showlegend=False))
    for k, (name, sub) in enumerate(df.groupby("モデル", sort=False)):
        fig.add_trace(go.Scatter(
            x=sub["類似度"], y=[short(c, 22) for c in sub["文"]], mode="markers+text", name=name,
            text=[f"{v:.2f}" for v in sub["類似度"]],
            textposition=["top center", "bottom center", "top right"][k % 3],
            marker=dict(size=14, color=MODEL_COLORS.get(name), line=dict(width=1, color="white")),
            customdata=sub["文"], hovertemplate="%{customdata}<br>" + name + ": %{x:.3f}<extra></extra>"))
    style(fig, 120 + 70 * len(cands))
    fig.update_layout(xaxis=dict(range=[0, 1.02], title="類似度", dtick=0.1),
                      yaxis=dict(autorange="reversed", title=None),
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    stats = df.groupby("モデル", sort=False)["類似度"].agg(["min", "max"])
    st.caption("モデルごとの範囲: " + " ／ ".join(
        f"{m} {r['min']:.2f}〜{r['max']:.2f}（幅 {r['max'] - r['min']:.2f}）" for m, r in stats.iterrows())
        + "。幅が広いモデルほど、近い文と遠い文の差がはっきり出ます。")


def sim_bump(df: pd.DataFrame, cands: list[str], models: list[str]) -> None:
    if len(models) < 2:
        st.info("順位の入れ替わりを見るには、モデルを2つ以上選んでください。")
        return
    df = df.assign(順位=df.groupby("モデル")["類似度"].rank(ascending=False, method="first").astype(int))
    palette = {c: GROUP_COLORS[i % len(GROUP_COLORS)] for i, c in enumerate(cands)}
    fig = go.Figure()
    for c in cands:
        sub = df[df["文"] == c].set_index("モデル").loc[models]
        fig.add_trace(go.Scatter(
            x=models, y=sub["順位"], mode="lines+markers", name=short(c, 22),
            line=dict(width=4, color=palette[c]), marker=dict(size=16),
            customdata=sub["類似度"], hovertemplate=c + "<br>%{x}: %{y} 位（%{customdata:.3f}）<extra></extra>"))
        fig.add_annotation(x=models[-1], y=sub["順位"].iloc[-1], text=short(c, 22), xanchor="left",
                           xshift=14, showarrow=False, font=dict(color=palette[c], size=13))
        fig.add_annotation(x=models[0], y=sub["順位"].iloc[0], text=short(c, 22), xanchor="right",
                           xshift=-14, showarrow=False, font=dict(color=palette[c], size=13))
    style(fig, 120 + 60 * len(cands))
    fig.update_layout(showlegend=False, margin=dict(l=190, r=190, t=30, b=10))
    fig.update_yaxes(autorange="reversed", tickvals=list(range(1, len(cands) + 1)),
                     ticktext=[f"{i} 位" for i in range(1, len(cands) + 1)], title=None)
    fig.update_xaxes(side="top", title=None)
    st.plotly_chart(fig, width="stretch")
    pivot = df.pivot(index="文", columns="モデル", values="順位")
    split = [c for c in cands if pivot.loc[c].nunique() > 1]
    st.caption(f"モデルによって順位が変わった文: {len(split)} / {len(cands)}"
               + (f"（{'、'.join(short(c) for c in split)}）" if split else "（全モデルで同じ順位）"))


def sim_target(base: str, cands: list[str], models: list[str], vecs_by_model: dict) -> None:
    order = list(range(len(cands)))
    angles = [360 * i / len(cands) for i in order]
    for col, name in zip(st.columns(len(models)), models):
        vecs = vecs_by_model[name]
        sims = vecs[1:] @ vecs[0]
        dist = 1 - sims
        rmax = float(max(dist.max(), 0.1)) * 1.15
        rings = [r for r in np.arange(0.1, 1.01, 0.1) if r <= rmax]
        fig = go.Figure()
        for i, (c, d, sim) in enumerate(zip(cands, dist, sims)):
            fig.add_trace(go.Scatterpolar(r=[0, d], theta=[angles[i], angles[i]], mode="lines",
                                          line=dict(color="#c9d3dd", width=2), hoverinfo="skip",
                                          showlegend=False))
        fig.add_trace(go.Scatterpolar(
            r=dist, theta=angles, mode="markers+text", showlegend=False,
            text=[f"{short(c, 13)}<br><b>{v:.2f}</b>" for c, v in zip(cands, sims)],
            textposition=["top center" if 0 <= a < 180 else "bottom center" for a in angles],
            textfont=dict(size=12),
            marker=dict(size=16, color=sims, colorscale="Teal", cmin=float(sims.min()) - 0.05,
                        cmax=float(sims.max()), line=dict(width=1, color="white")),
            customdata=cands, hovertemplate="%{customdata}<br>類似度 %{text}<extra></extra>"))
        fig.add_trace(go.Scatterpolar(r=[0], theta=[0], mode="markers", showlegend=False,
                                      marker=dict(size=26, symbol="star", color="#e0a31b",
                                                  line=dict(width=1, color="#8a5a00")),
                                      hovertemplate=base + "<extra>基準</extra>"))
        fig.update_layout(
            title=name, height=520, margin=dict(l=40, r=40, t=60, b=40),
            polar=dict(bgcolor=BG,
                       radialaxis=dict(range=[0, rmax], tickvals=rings,
                                       ticktext=[f"{1 - r:.1f}" for r in rings],
                                       tickfont=dict(size=10, color="#7a8794"), angle=180 / len(cands),
                                       gridcolor=GRID),
                       angularaxis=dict(visible=False)))
        col.plotly_chart(fig, width="stretch")
        col.caption(f"★ = 基準の文。円の目盛りは類似度。中心に近いほど似ている"
                    f"（いちばん近い: {short(cands[int(sims.argmax())], 16)}）。")


CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"


def sim_heatmap(base: str, cands: list[str], models: list[str], vecs_by_model: dict) -> None:
    labels = ["★"] + [CIRCLED[i] for i in range(len(cands))]
    st.markdown("　".join([f"**★** {base}"] + [f"**{l}** {c}" for l, c in zip(labels[1:], cands)]))
    for col, name in zip(st.columns(len(models)), models):
        vecs = vecs_by_model[name]
        sim = vecs @ vecs.T
        off = sim[~np.eye(len(sim), dtype=bool)]
        fig = px.imshow(sim, x=labels, y=labels, color_continuous_scale="Teal", text_auto=".2f",
                        zmin=float(off.min()), zmax=float(off.max()), title=name, aspect="equal")
        full = [base] + cands
        fig.update_traces(customdata=[[f"{full[i]} × {full[j]}" for j in range(len(full))] for i in range(len(full))],
                          hovertemplate="%{customdata}<br>類似度 %{z:.3f}<extra></extra>",
                          textfont=dict(size=13))
        fig.update_xaxes(side="top", tickfont=dict(size=15))
        fig.update_yaxes(tickfont=dict(size=15))
        style(fig, 460)
        fig.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=10, t=70, b=10))
        col.plotly_chart(fig, width="stretch")
    st.caption("★の行（いちばん上）が、基準の文との類似度。それ以外は比べたい文どうしの類似度です。")


def tab_similarity() -> None:
    st.subheader("2. 言葉の意味の近さを測ってみよう")
    st.caption("基準の文と比べたい文をベクトルにして、コサイン類似度（1に近いほど意味が近い）を計算します。")
    cosine_explainer()

    preset = st.radio("サンプル", list(SIM_PRESETS), horizontal=True, key="sim_preset")
    base_default, cands_default = SIM_PRESETS[preset]
    base = st.text_input("基準の文", base_default, key=f"base_{preset}").strip()
    cands_text = st.text_area("比べたい文（1行に1つ）", "\n".join(cands_default),
                              height=150, key=f"cands_{preset}")
    models = st.multiselect("比べるモデル", list(MODELS), default=list(MODELS),
                            format_func=MODELS.get, key="sim_models")
    view = st.radio("見せ方", SIM_VIEWS, horizontal=True, key="sim_view")
    st.info(SIM_HELP[view])

    cands = list(dict.fromkeys(c.strip() for c in cands_text.splitlines() if c.strip() and c.strip() != base))
    if not base or not cands or not models:
        st.warning("基準の文、比べたい文、モデルを入力・選択してください。")
        return
    if len(cands) > 20:
        st.warning("比べたい文が多いので、先頭の20件だけ使います。")
        cands = cands[:20]

    rows, vecs_by_model = [], {}
    for model in models:
        with st.spinner(f"{MODELS[model]} で計算中…"):
            vecs = safe_embed(model, [base] + cands)
        if vecs is None:
            continue
        vecs_by_model[MODELS[model]] = vecs
        for c, s in zip(cands, vecs[1:] @ vecs[0]):
            rows.append({"文": c, "モデル": MODELS[model], "類似度": float(s)})
    if not rows:
        return
    df = pd.DataFrame(rows)
    names = list(vecs_by_model)

    st.markdown(f"#### 基準：{base}")
    if view == "棒グラフ":
        sim_bars(df, names)
    elif view == "モデルのクセ":
        sim_strip(df, cands)
    elif view == "順位の入れ替わり":
        sim_bump(df, cands, names)
    elif view == "的（まと）":
        sim_target(base, cands, names, vecs_by_model)
    else:
        sim_heatmap(base, cands, names, vecs_by_model)

    with st.expander("数値の表（順位と類似度）"):
        table = df.pivot(index="文", columns="モデル", values="類似度").loc[cands, names]
        st.dataframe(table.rank(ascending=False, method="min").astype(int).astype(str) + " 位（"
                     + table.round(3).astype(str) + "）", width="stretch")
        st.download_button("CSV で保存", table.round(4).to_csv().encode("utf-8-sig"),
                           file_name="similarity.csv", mime="text/csv")

    with st.expander("見どころ"):
        st.markdown(
            "- 類似度の**数字の大きさはモデルごとにクセがある**（関係ない文でも 0.5 前後になることも）。比べるときは**順位**を見る\n"
            "- 同じ意味でも言い回しが違うと、どこまで近く出るか（「パソコン」と「PC」「端末」）\n"
            "- 「好き」と「嫌い」は反対の意味なのに、類似度は高く出やすい（話題が同じだから）\n"
            "- 日本語と英語で同じ意味の文が、日本語の似た文より近く出るか\n"
            "- 自分の業務の文で試すと、検索（3. AI 検索）に使えそうかの感触がつかめる"
        )


# ======================================================================
# 3. AI 検索
# ======================================================================

MANUALS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "manuals.json")

SEARCH_PRESETS = [
    "パソコンが動かなくなった",
    "会社を休みたい",
    "電車代を払い戻してほしい",
    "地震が来たらどうする？",
    "仕事で使う本を自腹で買った",
    "家から仕事をしたい",
    "怪しいメールが届いた",
    "社員証",
]

SEARCH_VIEWS = ["検索結果を比べる", "全文書のスコア", "文書の地図", "モデル比較"]

SEARCH_HELP = {
    "検索結果を比べる": "左が従来のキーワード検索（文字が一致した文書だけ）、右が AI による意味検索（意味が近い順）です。",
    "全文書のスコア": "意味検索は、すべての文書に「質問との近さ」の点数を付けて、高い順に並べているだけです。その点数を全部見せます。",
    "文書の地図": "文書と質問（★）を 2D 地図に置きます。★から線が引かれた文書が検索結果です。",
    "モデル比較": "同じ質問で、モデルごとに検索結果がどう変わるかを並べます。",
}

# 検索用の書式（各モデルの推奨）。質問と文書で書き方を変えると精度が上がる。
QUERY_FORMAT = {
    "qwen3-embedding:0.6b": "Instruct: Given a question from an employee, retrieve internal manual "
                            "passages that answer the question\nQuery: {q}",
    "embeddinggemma": "task: search result | query: {q}",
    "bge-m3": "{q}",
}
DOC_FORMAT = {
    "qwen3-embedding:0.6b": "{title}\n{body}",
    "embeddinggemma": "title: {title} | text: {body}",
    "bge-m3": "{title}\n{body}",
}

@st.cache_data(show_spinner=False)
def load_manuals() -> list[dict]:
    with open(MANUALS_PATH, encoding="utf-8") as f:
        return json.load(f)


def parse_docs(text: str) -> list[dict]:
    """「タイトル: 本文」の行を文書にする。"""
    docs = []
    for line in text.splitlines():
        line = line.strip().replace("：", ":", 1)
        if not line:
            continue
        title, _, body = line.partition(":") if ":" in line else (line[:20], "", line)
        docs.append({"category": "自分の文書", "title": title.strip(), "body": body.strip() or title.strip()})
    return docs


def category_palette(docs: list[dict]) -> dict:
    cats = list(dict.fromkeys(d["category"] for d in docs))
    return {c: GROUP_COLORS[i % len(GROUP_COLORS)] for i, c in enumerate(cats)}


def keyword_search(query: str, docs: list[dict], split_words: bool) -> tuple[list[int], list[str]]:
    terms = query.split() if split_words else [query.strip()]
    terms = [t for t in terms if t]
    hits = [i for i, d in enumerate(docs)
            if terms and all(t in d["title"] + d["body"] for t in terms)]
    return hits, terms


def semantic_scores(model: str, query: str, docs: list[dict], use_format: bool) -> np.ndarray | None:
    q = QUERY_FORMAT[model].format(q=query) if use_format else query
    texts = [(DOC_FORMAT[model] if use_format else "{title}\n{body}").format(**d) for d in docs]
    dvecs = safe_embed(model, texts)
    qvec = safe_embed(model, [q])
    if dvecs is None or qvec is None:
        return None
    return dvecs @ qvec[0]


def highlight(text: str, terms: list[str]) -> str:
    for t in sorted(set(terms), key=len, reverse=True):
        text = text.replace(t, f":orange-background[**{t}**]")
    return text


def doc_card(rank: int | None, doc: dict, palette: dict, score: float | None = None,
             terms: list[str] | None = None, keyword_hit: bool | None = None,
             compact: bool = False) -> None:
    with st.container(border=True):
        head = f"**{rank}位**　" if rank else ""
        st.markdown(f"{head}**{doc['title']}**　<span style='background:{palette[doc['category']]};"
                    f"color:white;border-radius:8px;padding:1px 8px;font-size:0.8em'>{doc['category']}</span>",
                    unsafe_allow_html=True)
        body = short(doc["body"], 40) if compact else doc["body"]
        body = highlight(body, terms) if terms else body
        st.markdown(f"<span style='font-size:0.9em;opacity:0.8'>{body}</span>"
                    if not terms else body, unsafe_allow_html=True)
        if score is not None:
            st.progress(float(np.clip(score, 0, 1)), text=f"類似度 {score:.3f}")
        if keyword_hit is False:
            st.caption("🔎 キーワードは一致していない文書です")


def search_compare(query, docs, palette, hits, terms, scores, top_k, model_name) -> None:
    left, right = st.columns(2)
    with left:
        st.markdown("### キーワード完全一致" if len(terms) <= 1 else "### キーワード一致（すべての単語を含む）")
        st.markdown(f"<div style='font-size:3em;font-weight:700;opacity:0.7'>{len(hits)} 件</div>",
                    unsafe_allow_html=True)
        if not hits:
            st.markdown("一致する文書がありません")
        for i in hits[:top_k]:
            doc_card(None, docs[i], palette, terms=terms)
        if len(hits) > top_k:
            st.caption(f"ほか {len(hits) - top_k} 件")
    with right:
        st.markdown(f"### AI による意味検索")
        st.markdown(f"<div style='font-size:3em;font-weight:700;color:#0f7c80'>上位 {top_k} 件</div>",
                    unsafe_allow_html=True)
        st.caption(f"モデル: {model_name}")
        for r, i in enumerate(np.argsort(-scores)[:top_k], start=1):
            doc_card(r, docs[i], palette, score=float(scores[i]), keyword_hit=i in hits)


def search_all_scores(docs, palette, scores, top_k, hits) -> None:
    order = np.argsort(scores)
    df = pd.DataFrame({
        "文書": [docs[i]["title"] for i in order],
        "類似度": scores[order],
        "カテゴリ": [docs[i]["category"] for i in order],
    })
    fig = px.bar(df, x="類似度", y="文書", orientation="h", color="カテゴリ",
                 color_discrete_map=palette, text="類似度")
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_yaxes(categoryorder="array", categoryarray=list(df["文書"]))
    cutoff = float(np.sort(scores)[-top_k])
    fig.add_vline(x=cutoff - 0.002, line_dash="dash", line_color="#d24b3a",
                  annotation_text=f"ここから上が上位 {top_k} 件", annotation_position="top")
    style(fig, 120 + 26 * len(docs))
    lo = float(scores.min())
    fig.update_layout(xaxis_range=[max(0, lo - 0.1), float(scores.max()) + 0.08],
                      yaxis_title=None, legend=dict(orientation="h", y=1.04))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"点数の幅: {scores.min():.2f}〜{scores.max():.2f}。"
               f"キーワード検索で一致した文書: {len(hits)} 件。")


def search_map(docs, palette, model, query, scores, top_k, use_format) -> None:
    texts = [(DOC_FORMAT[model] if use_format else "{title}\n{body}").format(**d) for d in docs]
    q = QUERY_FORMAT[model].format(q=query) if use_format else query
    vecs = safe_embed(model, texts + [q])
    if vecs is None:
        return
    xy, ratio = pca(vecs, 2)
    top = np.argsort(-scores)[:top_k]
    fig = go.Figure()
    for r, i in enumerate(top, start=1):
        fig.add_trace(go.Scatter(x=[xy[-1, 0], xy[i, 0]], y=[xy[-1, 1], xy[i, 1]], mode="lines",
                                 line=dict(color="#0f7c80", width=5 - min(r, 4)), hoverinfo="skip",
                                 showlegend=False))
    for cat in dict.fromkeys(d["category"] for d in docs):
        idx = [i for i, d in enumerate(docs) if d["category"] == cat]
        fig.add_trace(go.Scatter(
            x=xy[idx, 0], y=xy[idx, 1], mode="markers+text", name=cat,
            text=[(f"<b>{r}位 {docs[i]['title']}</b>" if i in top else docs[i]["title"])
                  for i in idx for r in [int(np.where(top == i)[0][0]) + 1 if i in top else 0]],
            textposition="top center", textfont=dict(size=11),
            marker=dict(size=[16 if i in top else 9 for i in idx], color=palette[cat],
                        line=dict(width=[2 if i in top else 0 for i in idx], color="#0f4c5c")),
            customdata=[f"{docs[i]['title']}<br>類似度 {scores[i]:.3f}" for i in idx],
            hovertemplate="%{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[xy[-1, 0]], y=[xy[-1, 1]], mode="markers+text", name="質問",
                             text=[f"<b>{short(query, 18)}</b>"], textposition="bottom center",
                             marker=dict(size=26, symbol="star", color="#e0a31b",
                                         line=dict(width=1, color="#8a5a00")),
                             hovertemplate=query + "<extra>質問</extra>"))
    style(fig, 640, hide_axes=True)
    fig.update_layout(legend=dict(orientation="h", y=1.05))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"同じカテゴリの文書は近くに集まります。地図は目安です（情報の約 {ratio:.0%}）。"
               "順位は元の次元の類似度で決まります。")


def search_models(docs, palette, query, models, top_k, use_format, hits) -> None:
    results = {}
    for col, model in model_columns(models):
        with col:
            st.markdown(f"#### {MODELS[model]}")
            with st.spinner("計算中…"):
                scores = semantic_scores(model, query, docs, use_format)
            if scores is None:
                continue
            results[MODELS[model]] = scores
            for r, i in enumerate(np.argsort(-scores)[:top_k], start=1):
                doc_card(r, docs[i], palette, score=float(scores[i]), keyword_hit=i in hits,
                         compact=True)
    if len(results) >= 2:
        tops = [set(np.argsort(-s)[:top_k]) for s in results.values()]
        common = set.intersection(*tops)
        st.caption(f"全モデルの上位 {top_k} 件に共通して入った文書: {len(common)} 件"
                   + (f"（{'、'.join(docs[i]['title'] for i in common)}）" if common else ""))


def tab_search() -> None:
    st.subheader("3. AI 検索エンジンを作ってみよう")
    st.caption("従来のキーワード検索と、Embedding を使った AI による意味検索の違いを体験します。"
               "業務への応用: 社内資料検索、過去の問い合わせ検索、類似案件検索、RAG")

    with st.expander("しくみ（図解）"):
        st.markdown(
            "1. **準備**: 社内マニュアルの各文書を、あらかじめベクトルに変換しておく\n"
            "2. **検索**: 入力された質問もベクトルに変換する\n"
            "3. **比較**: 質問のベクトルと、すべての文書のベクトルの類似度を計算する\n"
            "4. **結果**: 類似度が高い順に並べて、上位を表示する\n\n"
            "キーワード検索は「同じ文字があるか」しか見ないので、言い方が違うと見つかりません。"
            "意味検索は「意味が近いか」を見るので、「パソコン」と「PC」「端末」のような言い換えにも強くなります。"
        )

    source = st.radio("検索対象の文書", ["サンプルの社内マニュアル（24件）", "自分で入力する"],
                      horizontal=True, key="search_source")
    if source.startswith("サンプル"):
        docs = load_manuals()
    else:
        text = st.text_area("文書（1行に「タイトル: 本文」）",
                            "経費精算: 経費は月末までに精算システムで申請してください。\n"
                            "PC 故障: PC が起動しない場合は情報システム部へ連絡してください。\n"
                            "有給休暇: 有給は3営業日前までに申請してください。",
                            height=150, key="search_docs")
        docs = parse_docs(text)
    if len(docs) < 2:
        st.warning("文書を2件以上入力してください。")
        return
    palette = category_palette(docs)

    with st.expander(f"検索対象の文書を見る（{len(docs)} 件）"):
        st.dataframe(pd.DataFrame(docs).rename(columns={"category": "カテゴリ", "title": "タイトル",
                                                        "body": "本文"}),
                     width="stretch", hide_index=True)

    preset = st.radio("質問の例", SEARCH_PRESETS, horizontal=True, key="search_preset")
    query = st.text_input("検索したい文章", preset, key=f"query_{preset}").strip()

    c1, c2, c3 = st.columns([2, 2, 3])
    model = c1.selectbox("意味検索に使うモデル", list(MODELS), format_func=MODELS.get, key="search_model")
    top_k = c2.slider("表示する件数", 1, min(10, len(docs)), min(3, len(docs)), key="search_topk")
    with c3:
        split_words = st.toggle("キーワード検索で、スペースで区切った単語ごとに探す", key="search_split")
        use_format = st.toggle("検索用の書式を使う（推奨）", value=True, key="search_format",
                               help="各モデルが推奨する書き方で、質問と文書を区別して渡します。"
                                    "例: Qwen3 は質問の前に「何を探すか」の指示文を付ける。BGE-M3 は書式なし。")
    view = st.radio("見せ方", SEARCH_VIEWS, horizontal=True, key="search_view")
    st.info(SEARCH_HELP[view])

    if not query:
        st.warning("検索したい文章を入力してください。")
        return
    hits, terms = keyword_search(query, docs, split_words)

    if view == "モデル比較":
        models = st.multiselect("比べるモデル", list(MODELS), default=list(MODELS),
                                format_func=MODELS.get, key="search_models")
        if models:
            search_models(docs, palette, query, models, top_k, use_format, hits)
        return

    with st.spinner(f"{MODELS[model]} で検索中…"):
        scores = semantic_scores(model, query, docs, use_format)
    if scores is None:
        return
    if view == "検索結果を比べる":
        search_compare(query, docs, palette, hits, terms, scores, top_k, MODELS[model])
    elif view == "全文書のスコア":
        search_all_scores(docs, palette, scores, top_k, hits)
    else:
        search_map(docs, palette, model, query, scores, top_k, use_format)

    with st.expander("見どころ"):
        st.markdown(
            "- 「パソコンが動かなくなった」のように、文書と言い方が違うとキーワード検索では0件。意味検索なら見つかる\n"
            "- 「社員証」のような短い単語は、キーワード検索でも見つかる。ただし関係ない文書（複合機）も一緒に出る\n"
            "- 意味検索は必ず何かを返す。関係ない質問でも上位は出るので、点数の低さに注意（全文書のスコアで確認）\n"
            "- 「検索用の書式」をオフにすると、順位や点数がどう変わるか\n"
            "- 実際の業務では、キーワード検索と意味検索を組み合わせる（ハイブリッド検索）ことも多い"
        )


# ======================================================================
# 画面
# ======================================================================

st.set_page_config(page_title="Embedding ワークショップ", page_icon="🧭", layout="wide")
sidebar()
st.title("Embedding モデルを触ってみよう！")
st.caption("AI はどのように情報の意味を捉えているのか？　モデルは手元の Ollama で動かしています。")

t1, t2, t3 = st.tabs(["1. 言葉の地図", "2. 意味の近さ", "3. AI 検索"])
with t1:
    tab_map()
with t2:
    tab_similarity()
with t3:
    tab_search()
