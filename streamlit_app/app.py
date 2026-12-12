"""Streamlit demo: ontology-aware protein function prediction.

Frozen ESM-2 (650M) -> 3-layer MLP -> GO terms (MF / BP / CC), with GO-hierarchy consistency.
Run from the repo root:   streamlit run streamlit_app/app.py
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config as C                                   # noqa: E402
from embed import embed_shard                        # noqa: E402
from model import GOClassifier, enforce_hierarchy    # noqa: E402

ASPECTS = {"F": "Molecular Function", "P": "Biological Process", "C": "Cellular Component"}
VALID = set("ACDEFGHIKLMNPQRSTVWYXBZUO")

st.set_page_config(page_title="GO Function Predictor", page_icon="🧬", layout="wide")


# ----------------------------------------------------------------------------- loaders
@st.cache_resource(show_spinner="Loading ESM-2 650M (first time only)...")
def load_esm():
    from transformers import AutoTokenizer, EsmModel
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(C.ESM_MODEL)
    esm = EsmModel.from_pretrained(C.ESM_MODEL, add_pooling_layer=False).to(dev).eval()
    if dev.type == "cuda":
        esm = esm.half()
    return esm, tok, dev


@st.cache_resource(show_spinner="Loading classifier...")
def load_head(tag: str):
    path = C.MODELS / f"{tag}.pt"
    try:
        ck = torch.load(path, map_location="cpu")
    except Exception:                                 # older/newer torch pickle settings
        ck = torch.load(path, map_location="cpu", weights_only=False)
    clf = GOClassifier(ck["in_dim"], ck["n_terms"], C.HIDDEN, C.DROPOUT)
    clf.load_state_dict(ck["state"])
    clf.eval()
    mu = torch.as_tensor(ck["mu"], dtype=torch.float32)
    sd = torch.as_tensor(ck["sd"], dtype=torch.float32)
    return clf, mu, sd, ck.get("lam")


@st.cache_data
def load_terms_edges():
    terms = pd.read_csv(C.PROCESSED / "terms.tsv", sep="\t")
    edges = np.load(C.PROCESSED / "hierarchy.npy")
    return terms, edges


@st.cache_data(show_spinner=False)
def load_examples(n=6):
    """A few real test-split proteins from your own processed dataset."""
    p = C.PROCESSED / "proteins.tsv.gz"
    if not p.exists():
        return {}
    df = pd.read_csv(p, sep="\t", usecols=["accession", "split", "length", "sequence"])
    df = df[(df.split == "test") & (df.length.between(80, 600))]
    df = df.sample(min(n, len(df)), random_state=7)
    return {f"{r.accession} ({r.length} aa)": r.sequence.strip() for r in df.itertuples()}


# ----------------------------------------------------------------------------- logic
def parse_fasta(text: str):
    """Accepts FASTA (one or many records) or a bare amino-acid string."""
    text = text.strip()
    if not text:
        return {}
    if not text.startswith(">"):
        text = ">query_sequence\n" + text
    seqs, name, buf = {}, None, []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            if name:
                seqs[name] = "".join(buf)
            parts = line[1:].split("|")
            name = (parts[1] if len(parts) > 2 else line[1:].split()[0]) if line[1:].strip() else "seq"
            buf = []
        elif line:
            buf.append(re.sub(r"\s+", "", line).upper())
    if name:
        seqs[name] = "".join(buf)
    return {k: v for k, v in seqs.items() if v}


def check_seq(s: str):
    bad = sorted(set(s) - VALID)
    if bad:
        return f"invalid characters: {''.join(bad)}"
    if len(s) < C.MIN_SEQ_LEN:
        return f"too short (< {C.MIN_SEQ_LEN} aa)"
    return None


def run_prediction(seqs: dict, tag: str, enforce: bool):
    terms, edges = load_terms_edges()
    esm, tok, dev = load_esm()
    clf, mu, sd, _ = load_head(tag)
    ids = list(seqs)
    clipped = [seqs[i][: C.MAX_SEQ_LEN] for i in ids]
    t0 = time.time()
    E = embed_shard(esm, tok, clipped, dev, C.TOKEN_BUDGET)
    with torch.no_grad():
        P = torch.sigmoid(clf((torch.tensor(E, dtype=torch.float32) - mu) / sd))
        if enforce:
            P = enforce_hierarchy(P, torch.tensor(edges[:, 0]), torch.tensor(edges[:, 1]))
    return ids, P.numpy(), terms, time.time() - t0


def result_table(p_row: np.ndarray, terms: pd.DataFrame, aspect, thr: float, top: int):
    df = terms[["go_id", "name", "aspect"]].copy()
    df["confidence"] = p_row
    if aspect:
        df = df[df.aspect == aspect]
    df = df[df.confidence >= thr].sort_values("confidence", ascending=False).head(top)
    df["aspect"] = df.aspect.map(ASPECTS)
    return df.rename(columns={"go_id": "GO ID", "name": "Term", "aspect": "Ontology",
                              "confidence": "Confidence"}).reset_index(drop=True)


def show_table(df: pd.DataFrame):
    if df.empty:
        st.info("No terms above the confidence threshold. Lower it in the sidebar.")
        return
    st.dataframe(
        df, use_container_width=True, hide_index=True,
        column_config={"Confidence": st.column_config.ProgressColumn(
            "Confidence", min_value=0.0, max_value=1.0, format="%.3f")},
    )


# ----------------------------------------------------------------------------- UI
st.title("🧬 Ontology-Aware Protein Function Prediction")
st.caption("Frozen ESM-2 (650M) embeddings → 3-layer MLP → Gene Ontology terms, "
           "with a GO-hierarchy consistency constraint. Input: amino-acid sequence only.")

ckpts = sorted(p.stem for p in C.MODELS.glob("*.pt"))
with st.sidebar:
    st.header("Settings")
    if not ckpts:
        st.error("No checkpoints found in models/. Copy your trained .pt files there.")
        st.stop()
    default = ckpts.index("mlp_lam0.5") if "mlp_lam0.5" in ckpts else 0
    tag = st.selectbox("Model", ckpts, index=default,
                       help="baseline = no hierarchy loss; mlp_lam* = hierarchy-aware training")
    enforce = st.checkbox("Enforce GO hierarchy at inference", value=True,
                          help="Parent confidence = max(parent, children). Guarantees child ≤ parent.")
    thr = st.slider("Confidence threshold", 0.0, 1.0, 0.30, 0.05)
    top = st.slider("Max terms shown per ontology", 5, 50, 15)
    st.divider()
    if torch.cuda.is_available():
        st.success(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        st.warning("Running on CPU (slower)")

examples = load_examples()
c1, c2 = st.columns([3, 1])
with c2:
    choice = st.selectbox("Load an example", ["—"] + list(examples), help="Real proteins from the test split")
with c1:
    default_text = examples.get(choice, "") if choice != "—" else ""
    text = st.text_area("Paste a FASTA record or a raw amino-acid sequence", value=default_text,
                        height=170, key=f"in_{choice}", placeholder=">sp|P12345|MY_PROTEIN\nMKT...")
up = st.file_uploader("…or upload a FASTA file", type=["fasta", "fa", "faa", "txt"])
if up is not None:
    text = up.read().decode("utf-8", errors="ignore")

if st.button("Predict functions", type="primary"):
    seqs = parse_fasta(text)
    if not seqs:
        st.warning("Please provide a sequence.")
        st.stop()
    if len(seqs) > 20:
        st.warning("Using the first 20 sequences only.")
        seqs = dict(list(seqs.items())[:20])
    good = {}
    for k, v in seqs.items():
        err = check_seq(v)
        if err:
            st.error(f"{k}: {err}. Skipped.")
        else:
            good[k] = v
            if len(v) > C.MAX_SEQ_LEN:
                st.info(f"{k}: {len(v)} aa, truncated to {C.MAX_SEQ_LEN} (ESM-2 limit).")
    if good:
        with st.spinner("Embedding with ESM-2 and predicting..."):
            ids, P, terms, secs = run_prediction(good, tag, enforce)
        st.session_state["res"] = (ids, P, terms, secs, {i: len(good[i]) for i in ids})

if "res" in st.session_state:
    ids, P, terms, secs, lens = st.session_state["res"]
    st.success(f"Done: {len(ids)} sequence(s) in {secs:.1f}s")
    for i, acc in enumerate(ids):
        with st.expander(f"{acc}  ·  {lens[acc]} aa", expanded=(i == 0)):
            tabs = st.tabs(["All"] + list(ASPECTS.values()))
            with tabs[0]:
                allp = pd.concat([result_table(P[i], terms, a, thr, top) for a in ASPECTS])
                show_table(allp.sort_values("Confidence", ascending=False).reset_index(drop=True))
                st.download_button("Download CSV", allp.to_csv(index=False).encode(),
                                   file_name=f"{acc}_go_predictions.csv", mime="text/csv", key=f"dl_{acc}")
            for t, a in zip(tabs[1:], ASPECTS):
                with t:
                    show_table(result_table(P[i], terms, a, thr, top))

st.divider()
st.caption("Predictions are computational hypotheses (confidence scores), not experimentally verified "
           "annotations. Model trained on UniProt Swiss-Prot + UniProt-GOA with GO-hierarchy loss.")
