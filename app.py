import json, re, time, unicodedata
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
CFG = json.load(open(HERE / "model" / "config.json"))
CLASSES = CFG["classes"]
COLORS = {c: plt.cm.tab20(i) for i, c in enumerate(CLASSES)}
COLORS["neutral"] = (0.75, 0.75, 0.75, 1.0)


def clean_urdu(s):
    # same cleaning that was applied before the model was trained
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("ي", "ی").replace("ك", "ک").replace("ـ", "")
    s = re.sub("[ً-ٰٟ]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\b(\w+(?:\s+\w+){0,3}?)(?:\s+\1\b){3,}", r"\1", s)
    return s


def validate(df):
    # returns (clean dataframe or None, error message or None, list of warnings)
    notes = []
    df = df.copy()
    if "transcript" not in df.columns and "human_transcript" in df.columns:
        df["transcript"] = df["human_transcript"]
        notes.append("Column 'transcript' not found - using 'human_transcript' instead.")
    missing = [c for c in ("start_s", "transcript") if c not in df.columns]
    if missing:
        return None, "Missing required column(s): " + ", ".join(missing) + ". The CSV needs at least 'start_s' and 'transcript'.", notes
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    bad = int(df["start_s"].isna().sum())
    if bad == len(df):
        return None, "Column 'start_s' contains no valid numbers (seconds from the start of the episode).", notes
    if bad:
        notes.append(f"{bad} row(s) with a non-numeric start_s were dropped.")
        df = df.dropna(subset=["start_s"])
    df["transcript"] = df["transcript"].fillna("").astype(str)
    return df.reset_index(drop=True), None, notes


def build_head():
    d, c = CFG["dim"], len(CLASSES)
    if CFG["kind"] == "lr":
        return nn.Linear(d, c)
    return nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, c))


@st.cache_resource(show_spinner="Loading the model (only the first time)...")
def load_model():
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(CFG["encoder"])
    enc = AutoModel.from_pretrained(CFG["encoder"]).eval()
    head = build_head()
    head.load_state_dict(torch.load(HERE / "model" / "head.pt", map_location="cpu"))
    head.eval()
    mu = np.load(HERE / "model" / "mu.npy")
    sd = np.load(HERE / "model" / "sd.npy")
    return tok, enc, head, mu, sd


@torch.inference_mode()
def predict_probs(texts, tok, enc, head, mu, sd, progress=None, bs=16):
    n = len(texts)
    feats = np.zeros((n, CFG["dim"]), np.float32)
    order = np.argsort([len(t) for t in texts])
    for i in range(0, n, bs):
        idx = order[i:i + bs]
        batch = [CFG["prefix"] + texts[j] for j in idx]
        e = tok(batch, padding=True, truncation=True, max_length=CFG["max_len"], return_tensors="pt")
        h = enc(**e).last_hidden_state
        if CFG["pooling"] == "mean":
            m = e["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1)
        else:
            v = h[:, 0]
        feats[idx] = v.float().numpy()
        if progress is not None:
            progress(min(i + bs, n) / max(n, 1))
    x = torch.tensor((feats - mu) / sd, dtype=torch.float32)
    return F.softmax(head(x), 1).numpy()


def run_pipeline(df, model_bundle, progress=None):
    tok, enc, head, mu, sd = model_bundle
    texts = [clean_urdu(t) for t in df["transcript"]]
    has_text = np.array([len(t) > 0 for t in texts])
    out = df[["start_s"]].copy()
    out.insert(0, "clip", np.arange(1, len(df) + 1))
    out["minute"] = (out["start_s"] / 60).round(2)
    out["transcript"] = df["transcript"].values
    out["emotion"] = "no text"
    out["confidence"] = np.nan
    out["second_choice"] = ""
    if has_text.any():
        probs = predict_probs([t for t, k in zip(texts, has_text) if k], tok, enc, head, mu, sd, progress)
        top = probs.argsort(1)[:, ::-1]
        pos = np.where(has_text)[0]
        out.loc[pos, "emotion"] = [CLASSES[i] for i in top[:, 0]]
        out.loc[pos, "confidence"] = probs[np.arange(len(probs)), top[:, 0]].round(3)
        out.loc[pos, "second_choice"] = [CLASSES[i] for i in top[:, 1]]
    return out


def bin_shares(pred, bin_min=5):
    d = pred[pred["emotion"] != "no text"].copy()
    d["bin"] = (d["start_s"] // (bin_min * 60)).astype(int)
    sh = d.groupby(["bin", "emotion"]).size().unstack(fill_value=0)
    sh = sh.div(sh.sum(1), axis=0)
    sh.index = [f"{b * bin_min}-{(b + 1) * bin_min}" for b in sh.index]
    return sh


def trend_figure(pred):
    sh = bin_shares(pred)
    fig, ax = plt.subplots(figsize=(10, 4))
    bottom = np.zeros(len(sh))
    for c in [c for c in CLASSES if c in sh.columns]:
        ax.bar(sh.index, sh[c].values, bottom=bottom, color=COLORS[c], label=c)
        bottom += sh[c].values
    ax.set_xlabel("minutes from start (5-minute bins)")
    ax.set_ylabel("share of clips")
    ax.set_title("Emotion share per 5-minute bin")
    ax.legend(ncol=4, fontsize=8, bbox_to_anchor=(1.0, -0.25))
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    return fig


def timeline_figure(pred):
    d = pred[pred["emotion"] != "no text"]
    order = [c for c in CLASSES if c in set(d["emotion"])]
    y = d["emotion"].map({c: i for i, c in enumerate(order)})
    fig, ax = plt.subplots(figsize=(10, 3.5 + 0.2 * len(order)))
    ax.plot(d["minute"], y, color="lightgrey", lw=0.8, zorder=1)
    ax.scatter(d["minute"], y, c=[COLORS[e] for e in d["emotion"]], s=28, zorder=2, edgecolor="k", linewidth=0.3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlabel("minutes from start")
    ax.set_title("Predicted emotion of every clip")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="Urdu podcast emotion trends", layout="wide")
    st.title("Emotion trends in an Urdu podcast")
    st.caption("Upload a transcribed episode CSV (needs at least the columns start_s and transcript). "
               "Nothing is stored; the file is processed in memory.")
    with st.sidebar:
        st.subheader("Model")
        st.write(f"Encoder: `{CFG['encoder']}` ({CFG['pooling']} pooling)")
        st.write(f"Classifier head: {CFG['kind'].upper()} over {len(CLASSES)} emotions")
        st.write(f"Held-out episodes: macro-F1 {CFG['heldout_macro_f1']}, UAR {CFG['heldout_uar']}")
        st.info("Text-only model: it cannot hear tone, so sarcasm and mild emotions are often predicted as neutral.")
    up = st.file_uploader("Episode CSV", type=["csv"])
    if up is None:
        st.stop()
    try:
        raw = pd.read_csv(up, encoding="utf-8-sig")
    except Exception as ex:
        st.error(f"Could not read the file as a CSV: {ex}")
        st.stop()
    df, err, notes = validate(raw)
    for n in notes:
        st.warning(n)
    if err:
        st.error(err)
        st.stop()
    key = (up.name, up.size)
    if st.session_state.get("key") != key:
        bundle = load_model()
        bar = st.progress(0.0, text="Predicting emotions...")
        t0 = time.time()
        pred = run_pipeline(df, bundle, progress=lambda f: bar.progress(f, text=f"Predicting emotions... {int(f * 100)}%"))
        bar.empty()
        st.session_state["key"], st.session_state["pred"], st.session_state["secs"] = key, pred, time.time() - t0
    pred, secs = st.session_state["pred"], st.session_state["secs"]
    nn_share = float((pred["emotion"].isin(["neutral", "no text"]) == False).mean())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clips", len(pred))
    c2.metric("Length (min)", f"{pred['start_s'].max() / 60:.0f}")
    c3.metric("Non-neutral clips", f"{nn_share:.0%}")
    c4.metric("Processing time", f"{secs:.0f} s")
    t1, t2, t3 = st.tabs(["Predictions table", "Emotion trends (5-min bins)", "Per-clip timeline"])
    with t1:
        st.dataframe(pred, use_container_width=True, height=420)
        st.download_button("Download predictions (CSV)", pred.to_csv(index=False).encode("utf-8-sig"),
                           file_name="predicted_emotions.csv", mime="text/csv")
    with t2:
        st.pyplot(trend_figure(pred))
        st.dataframe(bin_shares(pred).round(3))
    with t3:
        st.pyplot(timeline_figure(pred))


if __name__ == "__main__":
    main()
