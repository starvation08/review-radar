import pandas as pd, requests, streamlit as st

API = "http://127.0.0.1:8000/analyze"
st.title("ReviewRadar")
st.caption("Find what customers complain about")

df = pd.read_csv("data/insights.csv")
brands = st.multiselect("Compare up to two brands", sorted(df.brand.unique()),
                        max_selections=2)

if brands:
    d = df[df.brand.isin(brands)].assign(neg=lambda x: x.sentiment.eq("Negative"))
    stats = d.groupby(["aspect", "brand"]).neg.agg(["mean", "sum", "count"])
    st.subheader("Share of mentions that are negative")
    st.bar_chart(stats["mean"].unstack(), stack=False)
    st.dataframe(stats.rename(columns={"mean": "negative share",
                 "sum": "negative mentions", "count": "all mentions"}))

    for b in brands:
        bad = d[(d.brand == b) & d.neg]
        if len(bad):
            worst = bad.aspect.value_counts().index[0]
            st.error(f"{b}: fix {worst} first")
            for s in bad[bad.aspect == worst].sentence.head(3):
                st.text("• " + s.replace("<br />", " ")[:300])

def analyze(text):
    r = requests.post(API, json={"text": text[:5000]}, timeout=60)
    r.raise_for_status()
    return r.json()

st.subheader("Try a review")
text = st.text_area("Review text", max_chars=5000)
if st.button("Analyze") and text.strip():
    st.json(analyze(text))

st.subheader("Upload a CSV with a 'text' column (first 200 rows)")
file = st.file_uploader("CSV file", type="csv")
if file:
    up = pd.read_csv(file)
    if "text" not in up.columns:
        st.error("The CSV needs a column named 'text'.")
    else:
        texts = [t for t in up.text.dropna().astype(str).head(200) if t.strip()]
        rows = [{"text": t, "overall": analyze(t)["overall"]} for t in texts]
        out = pd.DataFrame(rows, columns=["text", "overall"])
        st.bar_chart(out.overall.value_counts())
        st.download_button("Download results", out.to_csv(index=False), "results.csv")