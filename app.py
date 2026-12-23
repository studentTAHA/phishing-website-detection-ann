"""STEP 3: Streamlit app - live prediction."""
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import FEATURE_NAMES, extract_features, get_host

st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")

if not os.path.exists("model.joblib"):
    st.error("model.joblib not found. Run this first: python train.py")
    st.stop()


@st.cache_resource
def load():
    return joblib.load("model.joblib")


art = load()
model, scaler = art["model"], art["scaler"]


def predict(matrix):
    return model.predict_proba(scaler.transform(matrix))[:, 1]


def vector(url):
    f = extract_features(url)
    return np.array([f[n] for n in FEATURE_NAMES], dtype=float)


def explain(x):
    """Replace each feature with a typical legitimate value and measure the change in risk."""
    variants = np.tile(x, (len(x), 1))
    np.fill_diagonal(variants, art["typical"])
    impact = predict([x])[0] - predict(variants)
    return pd.DataFrame({"Feature": FEATURE_NAMES, "Value": x.round(2),
                         "Risk impact": impact.round(3)}).sort_values("Risk impact", ascending=False)


st.title("🛡️ Phishing Website Detection using ANN")
st.caption("Muhammad Taha Mohsin | 24108222 | BS(AI) 5th Semester | SZABIST Islamabad")

threshold = st.sidebar.slider("Phishing threshold", 0.1, 0.9, 0.5, 0.05,
                              help="A lower threshold is stricter")
st.sidebar.write(f"Trained on {art['n_sites']:,} unique websites")
st.sidebar.write("Network: 19 → 64 → 32 → 16 → 1")

live, batch, perf, about = st.tabs(["Live check", "Bulk check", "Model performance", "How it works"])

with live:
    url = st.text_input("Website URL", placeholder="https://example.com/login")
    if url:
        host = get_host(url)
        if "." not in host:
            st.warning("Enter a complete website address, for example google.com")
        else:
            x = vector(url)
            p = float(predict([x])[0])
            if p >= threshold:
                st.error(f"Likely phishing: {host}")
            elif p >= threshold * 0.6:
                st.warning(f"Suspicious, be careful: {host}")
            else:
                st.success(f"Looks legitimate: {host}")
            st.metric("Phishing probability", f"{p:.1%}")
            st.progress(min(max(p, 0.0), 1.0))
            st.subheader("Why the model made this decision")
            table = explain(x)
            st.bar_chart(table.head(6).set_index("Feature")["Risk impact"])
            with st.expander("All 19 features"):
                st.dataframe(table, hide_index=True)
            st.caption("Only the domain name is analysed. Page content is not checked.")

with batch:
    text = st.text_area("One URL per line", "google.com\nparhlo.com\nsecure-login.paypal-verify.xyz")
    file = st.file_uploader("Or upload a CSV (column: URL)", type="csv")
    if st.button("Check all"):
        urls = [u.strip() for u in text.splitlines() if u.strip()]
        if file is not None:
            data = pd.read_csv(file)
            if "URL" not in data.columns:
                st.error("The CSV must have a column named 'URL'")
                st.stop()
            urls = data["URL"].dropna().astype(str).tolist()
        if urls:
            probs = predict([vector(u) for u in urls])
            out = pd.DataFrame({"URL": urls, "Phishing probability": probs.round(3),
                                "Verdict": np.where(probs >= threshold, "Phishing", "Legitimate")})
            st.dataframe(out, hide_index=True)
            st.download_button("Download results", out.to_csv(index=False), "results.csv")

with perf:
    st.subheader("ANN vs baseline (unseen test data)")
    st.dataframe(art["results"].style.format("{:.2%}"))
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        st.dataframe(pd.DataFrame(art["confusion"],
                                  index=["Actual legitimate", "Actual phishing"],
                                  columns=["Predicted legitimate", "Predicted phishing"]))
        st.subheader("Training loss")
        st.line_chart(pd.DataFrame({"Loss": art["loss"]}))
    with right:
        st.subheader("ROC curve")
        st.line_chart(art["roc"], x="False positive rate", y="True positive rate")
        st.subheader("Validation accuracy")
        st.line_chart(pd.DataFrame({"Accuracy": art["val"]}))

with about:
    st.markdown("""
1. **Input:** only the hostname is taken from the URL.
2. **Feature engineering:** 19 lexical features (length, entropy, hyphens, suspicious words and so on).
3. **Scaling:** StandardScaler.
4. **ANN:** 3 hidden layers (ReLU), sigmoid output, Adam optimizer, early stopping.
5. **Output:** phishing probability.

**Bias fix:** every legitimate URL in the dataset starts with `https://www.` and has no path,
so scheme, www and path are ignored. Otherwise the model would learn that shortcut.

**Limitations:** hacked genuine websites and malicious page content are not detected.
""")