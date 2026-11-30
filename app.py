import io
import json
import os
from collections import Counter
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from sklearn.manifold import TSNE
from embedder import embed
from library import add_examples, load_library, delete_class
from prototypes import build_protos, predict

st.set_page_config(page_title="ShowMeOnce", layout="wide")
types = ["png", "jpg", "jpeg"]


@st.cache_data
def embed_bytes(data):
    return embed([Image.open(io.BytesIO(data))])[0]


@st.cache_data
def run_tsne(x, perplexity):
    return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=0).fit_transform(x)


def load_json(name):
    path = os.path.join("results", name)
    if not os.path.exists(path):
        st.info(f"{name} not found, run the script that creates it first")
        return None
    return json.load(open(path))


def mean_std(d, n):
    v = d[str(n)]
    return np.mean(v), np.std(v)


def teach_page():
    st.header("Teach a new class")
    name = st.text_input("Class name").strip()
    files = st.file_uploader("Upload 3-5 photos", type=types, accept_multiple_files=True)
    if st.button("Save to library"):
        # the name becomes a folder name, so only allow plain characters
        plain = name.replace(" ", "").replace("-", "").replace("_", "")
        if not plain.isalnum():
            st.error("Class name can only have letters, numbers, spaces, - and _")
        elif not 3 <= len(files) <= 5:
            st.error("Upload between 3 and 5 photos")
        else:
            with st.spinner("Embedding photos..."):
                add_examples(name, [Image.open(f) for f in files])
            st.success(f"Saved {len(files)} examples for {name}")


def recognize_page():
    st.header("Recognize an image")
    feats, labels, thumbs = load_library()
    if len(labels) == 0:
        st.warning("The library is empty, teach a class first")
        return
    f = st.file_uploader("Upload a query image", type=types)
    if f is None:
        return
    q = embed_bytes(f.getvalue())
    names, protos = build_protos(feats, labels)
    top3, label = predict(q, names, protos)

    left, right = st.columns(2)
    left.image(f, caption="query", width=300)
    if label == "unknown":
        right.warning(f"Unknown: best similarity {top3[0][1]:.2f} is below the threshold")
    else:
        right.success(f"Prediction: {label}")
    fig = px.bar(x=[s for _, s in top3][::-1], y=[n for n, _ in top3][::-1], orientation="h",
                 range_x=[0, 1], labels={"x": "cosine similarity", "y": ""})
    right.plotly_chart(fig)

    best = int((feats @ q).argmax())
    st.image(thumbs[best], caption=f"closest example (class: {labels[best]})")


def library_page():
    st.header("Library")
    feats, labels, thumbs = load_library()
    if len(labels) == 0:
        st.info("The library is empty")
        return
    for name, n in Counter(labels).items():
        with st.expander(f"{name} ({n} examples)"):
            st.image([t for t, l in zip(thumbs, labels) if l == name], width=100)
            more = st.file_uploader("Add more examples", type=types, accept_multiple_files=True, key="up_" + name)
            c1, c2 = st.columns(2)
            if c1.button("Add", key="add_" + name) and more:
                add_examples(name, [Image.open(f) for f in more])
                st.rerun()
            if c2.button("Delete class", key="del_" + name):
                delete_class(name)
                st.rerun()


def benchmark_page():
    st.header("Benchmark: accuracy vs examples per class")
    res = load_json("benchmark.json")
    if res is None:
        return
    ns = res["ns"]
    fig = go.Figure()
    table = {"examples per class": ns}
    for key, title in [("prototype", "CLIP prototype"), ("finetuned", "Fine-tuned resnet18")]:
        ms = [mean_std(res[key], n) for n in ns]
        m = [a for a, b in ms]
        s = [b for a, b in ms]
        fig.add_trace(go.Scatter(x=ns, y=m, error_y=dict(type="data", array=s), mode="lines+markers", name=title))
        table[title] = [f"{a:.3f} +- {b:.3f}" for a, b in ms]
    fig.update_layout(xaxis_title="examples per class", yaxis_title="accuracy", xaxis_type="log")
    st.plotly_chart(fig)
    st.dataframe(pd.DataFrame(table))


def explorer_page():
    st.header("Embedding explorer")
    source = st.radio("Embeddings from", ["Library", "Benchmark (seed 0 train set)"], horizontal=True)
    if source == "Library":
        feats, labels, _ = load_library()
    else:
        path = "results/cache_seed0.npz"
        if not os.path.exists(path):
            st.info("Run benchmark.py first")
            return
        feats = np.load(path)["tr"]
        # train embeddings are stored class by class, 50 per class
        labels = [f"class {i}" for i in range(20) for _ in range(50)]
    if len(feats) < 5:
        st.info("Need at least 5 embeddings to plot")
        return

    names, protos = build_protos(feats, labels)
    x = np.concatenate([feats, protos])
    xy = run_tsne(x, float(min(30, len(x) - 1)))
    df = pd.DataFrame({
        "x": xy[:, 0], "y": xy[:, 1],
        "class": list(labels) + list(names),
        "kind": ["example"] * len(labels) + ["prototype"] * len(names),
    })
    fig = px.scatter(df, x="x", y="y", color="class", symbol="kind", hover_name="class",
                     symbol_map={"example": "circle", "prototype": "star"})
    fig.update_traces(marker_size=8)
    fig.update_traces(marker_size=18, selector=dict(marker_symbol="star"))
    st.plotly_chart(fig)


def ablations_page():
    st.header("Ablations")
    res = load_json("ablations.json")
    if res is None:
        return
    ns = res["ns"]
    keys = [k for k in res if k != "ns"]
    fig = go.Figure()
    for k in keys:
        ms = [mean_std(res[k], n) for n in ns]
        fig.add_trace(go.Scatter(x=ns, y=[a for a, b in ms], error_y=dict(type="data", array=[b for a, b in ms]),
                                 mode="lines+markers", name=k.replace("_", " ")))
    fig.update_layout(xaxis_title="examples per class", yaxis_title="accuracy", xaxis_type="log")
    st.plotly_chart(fig)

    n = st.select_slider("Examples per class", ns)
    df = pd.DataFrame({"setup": [k.replace("_", " ") for k in keys], "accuracy": [mean_std(res[k], n)[0] for k in keys]})
    st.plotly_chart(px.bar(df, x="setup", y="accuracy"))


pages = {
    "Teach": teach_page,
    "Recognize": recognize_page,
    "Library": library_page,
    "Benchmark": benchmark_page,
    "Embedding explorer": explorer_page,
    "Ablations": ablations_page,
}
choice = st.sidebar.radio("ShowMeOnce", list(pages))
pages[choice]()
