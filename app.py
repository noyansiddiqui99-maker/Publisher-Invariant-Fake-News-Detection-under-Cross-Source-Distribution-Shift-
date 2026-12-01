"""Streamlit GUI for the fake news classifier. Run with:  streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from predict import mask_text  # same masking rule the model was trained with

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "tfidf_logreg.pkl"
RESULTS = BASE / "results"
REPO = "https://github.com/noyansiddiqui99-maker/Publisher-Invariant-Fake-News-Detection-under-Cross-Source-Distribution-Shift-"
TUNED = -0.162

SAMPLE_FAKE = (
    "Sources say actress Mara Quill and singer Devon Vale have secretly split after months of bitter "
    "arguments. According to an insider close to the pair, Quill moved out of their shared home last week "
    "and is refusing to take his calls. The source claims friends are shocked, because the couple had "
    "reportedly been planning a lavish wedding this summer. Neither star has commented."
)
SAMPLE_REAL = (
    "The network announced on Tuesday that the drama series Harbor Lane has been renewed for a third season. "
    "The new season will include ten episodes, with filming set to begin in the spring. The show follows a "
    "family running a small boatyard on the coast. In a statement, the producers thanked viewers for their "
    "support and said the main cast will return. An air date will be announced later."
)

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    .hero {padding: 1.2rem 1.5rem; border-radius: 12px; margin-bottom: 1rem;
           background: linear-gradient(135deg, #1f3a5f, #3b6ea5); color: #fff;}
    .hero h1 {margin: 0; font-size: 2rem; color: #fff;}
    .hero p {margin: .3rem 0 0; opacity: .9;}
    .verdict {padding: 1rem 1.2rem; border-radius: 10px; font-size: 1.5rem; font-weight: 700;
              text-align: center; margin-bottom: .5rem;}
    .fake {background: #fdecea; color: #b3261e; border: 1px solid #f3b8b3;}
    .real {background: #e8f5e9; color: #1b6e2d; border: 1px solid #a9d8b0;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource  # load the model once
def load_model():
    return joblib.load(MODEL_PATH)


def explain(model, cleaned, top=8):
    """Words in this article that push the score up (fake) or down (real)."""
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    coo = vec.transform([cleaned]).tocoo()
    df = pd.DataFrame(
        {"word": vec.get_feature_names_out()[coo.col], "effect": coo.data * clf.coef_[0][coo.col]}
    )
    fake = df[df.effect > 0].nlargest(top, "effect")
    real = df[df.effect < 0].nsmallest(top, "effect")
    return fake, real


def show_table(name):
    path = RESULTS / name
    if path.exists():
        st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
    else:
        st.warning(f"Missing file: results/{name}")


def show_figure(name):
    path = RESULTS / name
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.warning(f"Missing file: results/{name}")


def set_text(value):
    st.session_state.article = value
    st.session_state.pop("result", None)


def set_threshold(value):
    st.session_state.threshold = value


st.session_state.setdefault("threshold", 0.0)
st.session_state.setdefault("article", "")

# ---------------- header ----------------
st.markdown(
    '<div class="hero"><h1>📰 Fake News Detector</h1>'
    "<p>TF-IDF + Logistic Regression trained on FakeNewsNet · Group F26-08</p></div>",
    unsafe_allow_html=True,
)

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    st.slider("Decision threshold", -1.0, 1.0, step=0.01, key="threshold",
              help="A score above the threshold is labelled FAKE.")
    c1, c2 = st.columns(2)
    c1.button("Default (0)", on_click=set_threshold, args=(0.0,), width="stretch")
    c2.button(f"Tuned ({TUNED})", on_click=set_threshold, args=(TUNED,), width="stretch")
    st.caption("Tuned threshold (report Section 5.3) finds more fake articles but gives more false alarms.")
    st.divider()
    st.warning(
        "Trained mostly on entertainment news (GossipCop). It misses many fake articles "
        "and does not transfer to other sources such as PolitiFact."
    )

check_tab, results_tab, about_tab = st.tabs(["🔍 Check article", "📊 Results", "ℹ️ About"])

# ---------------- check tab ----------------
with check_tab:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Article")
        b1, b2, b3 = st.columns(3)
        b1.button("Fake-style sample", on_click=set_text, args=(SAMPLE_FAKE,), width="stretch")
        b2.button("Real-style sample", on_click=set_text, args=(SAMPLE_REAL,), width="stretch")
        b3.button("Clear", on_click=set_text, args=("",), width="stretch")
        text = st.text_area("Paste the full article text", key="article", height=280,
                            label_visibility="collapsed", placeholder="Paste the full article text here…")
        words = len(text.split())
        st.caption(f"{words} words" + ("" if words >= 50 else " · the model expects 50 or more"))
        run = st.button("Check article", type="primary", width="stretch")

    if run:
        cleaned = mask_text(text)
        if not cleaned:
            st.session_state.pop("result", None)
            left.error("Please paste some article text first.")
        else:
            model = load_model()
            score = float(model.decision_function([cleaned])[0])
            st.session_state.result = {"score": score, "cleaned": cleaned, "words": words}

    with right:
        st.subheader("Result")
        res = st.session_state.get("result")
        if not res:
            st.info("Paste an article or load a sample, then click **Check article**.")
        else:
            thr, score = st.session_state.threshold, res["score"]
            is_fake = score > thr
            st.markdown(
                f'<div class="verdict {"fake" if is_fake else "real"}">'
                f'{"FAKE" if is_fake else "REAL"}</div>',
                unsafe_allow_html=True,
            )
            m1, m2 = st.columns(2)
            m1.metric("Model score", f"{score:+.3f}")
            m2.metric("Threshold", f"{thr:+.3f}")
            st.progress(min(max((score + 3) / 6, 0.0), 1.0), text="Score position (−3 real … +3 fake)")
            if res["words"] < 50:
                st.warning("Fewer than 50 words: the result is unreliable.")
            st.caption("The score is not a probability, and this is a model prediction, not a fact check.")
            st.download_button(
                "Download result (CSV)",
                pd.DataFrame([{"prediction": "FAKE" if is_fake else "REAL", "score": round(score, 4),
                               "threshold": thr, "words": res["words"]}]).to_csv(index=False),
                file_name="prediction.csv", mime="text/csv", width="stretch",
            )

    if st.session_state.get("result"):
        st.divider()
        st.subheader("Why this prediction?")
        st.caption("Words in this article that moved the score the most (weight × TF-IDF value).")
        fake_w, real_w = explain(load_model(), st.session_state.result["cleaned"])
        e1, e2 = st.columns(2)
        with e1:
            st.markdown("**Pushes toward FAKE**")
            if fake_w.empty:
                st.write("None")
            else:
                st.bar_chart(fake_w.set_index("word")["effect"], color="#b3261e", horizontal=True)
        with e2:
            st.markdown("**Pushes toward REAL**")
            if real_w.empty:
                st.write("None")
            else:
                st.bar_chart((-real_w.set_index("word")["effect"]), color="#1b6e2d", horizontal=True)
        st.caption("Mostly celebrity names and words like “source” and “insider”: the model reacts to "
                   "tabloid style, not to whether the claim is true (report Section 5.1).")

# ---------------- results tab ----------------
with results_tab:
    st.caption("Saved by the Phase 5 notebook. The sidebar threshold does not change these.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("LR F1, random split", "0.631")
    k2.metric("LR F1, unseen publishers", "0.614")
    k3.metric("GossipCop → PolitiFact recall", "0.122")
    k4.metric("Articles / publishers", "2,095 / 385")

    t1, t2, t3, t4 = st.tabs(["Publishers", "Sources", "Other models", "Errors & threshold"])
    with t1:
        st.markdown("**Random split vs unseen publishers (20 seeds)**")
        show_table("phase5_drop_table.csv")
        show_figure("fig_f1_per_seed.png")
        st.markdown("**Is the publisher name a shortcut?**")
        show_table("phase5_publisher_shortcut.csv")
    with t2:
        st.markdown("**Training on one source, testing on the other**")
        show_table("phase5_cross_source.csv")
    with t3:
        st.markdown("**MiniLM embeddings + Logistic Regression**")
        show_table("phase5_transformer_drop_table.csv")
        st.markdown("**Adversarial publisher-invariant MLP**")
        show_table("phase5_adversarial_drop_table.csv")
    with t4:
        st.markdown("**Errors by publisher**")
        show_figure("fig_publisher_errors.png")
        with st.expander("Show table"):
            show_table("phase5_publisher_errors.csv")
        st.markdown("**Threshold tuning**")
        show_table("phase5_threshold.csv")
        show_figure("fig_source_recall.png")

# ---------------- about tab ----------------
with about_tab:
    st.subheader("Publisher-Invariant Fake News Detection under Cross-Source Distribution Shift")
    st.write("**Group F26-08:** Sanan Zahid (24L-2580), Noyan Siddiqui (24L-2593), Munam Ansari (24L-2525)")
    st.write(
        "We test whether a text-based fake news classifier trained on FakeNewsNet keeps its performance on "
        "news outlets it has never seen, and on a different news source. The publisher is never a model "
        "input; website names are masked from the text."
    )
    st.markdown("**Main findings**")
    st.table(pd.DataFrame({
        "Question": ["Unseen publishers", "Publisher name a shortcut?", "Sentence embeddings",
                     "Adversarial training", "Unseen source", "Main error"],
        "Result": [
            "F1 0.631 random vs 0.614 held-out; drop not clearly different from zero",
            "Balanced accuracy 0.636 on random split falls to 0.500 on unseen publishers",
            "MiniLM + LR: same picture (F1 0.599 held-out)",
            "No measurable gain (F1 0.589 / 0.593 / 0.587)",
            "GossipCop → PolitiFact: recall 0.122, ROC-AUC 0.386 (below chance)",
            "Missed fake news; tuning the threshold raises recall but also false alarms",
        ],
    }).set_index("Question"))
    st.markdown("**Limitations**")
    st.markdown(
        "- Only 2,095 usable articles, mostly GossipCop; PolitiFact has 144.\n"
        "- Held-out scores are unstable and intervals are wide.\n"
        "- This demo uses the TF-IDF + Logistic Regression model; MiniLM and the adversarial model are not saved.\n"
        "- It predicts a label from writing style and cannot check facts."
    )
    st.link_button("GitHub repository", REPO)