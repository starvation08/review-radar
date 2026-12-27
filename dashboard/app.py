import sys, html
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import altair as alt, pandas as pd, streamlit as st
from src.predict import predict
from src.aspects import tag

st.set_page_config(page_title="ReviewRadar", layout="wide")
st.html("""<style>
.block-container {max-width: 1080px; padding-top: 3.5rem;}
.brand {font-size: 1.6rem; font-weight: 700; letter-spacing: -.02em;}
.sub, .label {color: #8b93a1;}
.card {background: #151a22; border: 1px solid #242b36; border-radius: 10px;
       padding: 20px 22px; margin-bottom: 12px;}
.label {font-size: .72rem; text-transform: uppercase; letter-spacing: .08em;}
.value {font-size: 1.7rem; font-weight: 600; margin: 2px 0 14px;}
.quote {border-left: 2px solid #2f3846; padding-left: 12px; margin: 10px 0;
        color: #b8bec9; font-size: .9rem;}
</style>""")

def card(body):
    st.html(f'<div class="card">{body}</div>')

def metric(label, value):
    return (f'<div class="label">{label}</div>'
            f'<div class="value">{html.escape(str(value))}</div>')

def quote(text):
    return f'<div class="quote">{html.escape(text.replace("<br />", " ")[:220])}</div>'

def analyze(text):
    text = text[:5000]
    found = tag(text)
    labels = predict([s for _, s in found]) if found else []
    return predict([text])[0], [(a, s, l) for (a, s), l in zip(found, labels)]

@st.cache_data
def load():
    full = Path("data/insights.csv")
    return pd.read_csv(full if full.exists() else "demo/insights.csv")

df = load()
st.html('<div class="brand">ReviewRadar</div>'
        '<div class="sub">Complaint intelligence for phone accessory brands</div>')

compare, single, batch = st.tabs(["Brand comparison", "Review analysis", "Bulk upload"])

with compare:
    brands = st.multiselect("Brands", sorted(df.brand.unique()),
                            default=["Spigen", "OtterBox"], max_selections=2)
    if not brands:
        st.info("Select up to two brands.")
    else:
        d = df[df.brand.isin(brands)].assign(neg=lambda x: x.sentiment.eq("Negative"))
        for col, b in zip(st.columns(len(brands)), brands):
            mine = d[d.brand == b]
            bad = mine[mine.neg]
            worst = bad.aspect.value_counts().index[0] if len(bad) else "None"
            examples = bad[bad.aspect == worst].sentence.dropna().head(3)
            with col:
                card(f'<div class="brand">{html.escape(b)}</div><br>'
                     + metric("Priority fix", worst.title())
                     + metric("Negative mentions", f"{mine.neg.mean():.0%}")
                     + metric("Total mentions", f"{len(mine):,}")
                     + "".join(quote(s) for s in examples))

        stats = (d.groupby(["aspect", "brand"]).neg
                 .agg(share="mean", negative="sum", mentions="count").reset_index())
        st.markdown("#### Negative share by aspect")
        chart = alt.Chart(stats).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("aspect:N", title=None, sort="-x"),
            yOffset="brand:N",
            x=alt.X("share:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("brand:N", title=None,
                            scale=alt.Scale(domain=brands,
                                            range=["#4f7cff", "#8b93a1"][:len(brands)]),
                            legend=alt.Legend(orient="top")),
            tooltip=["brand", "aspect", alt.Tooltip("share:Q", format=".0%"),
                     "negative", "mentions"],
        ).properties(height=360)
        st.altair_chart(chart)
        with st.expander("View data"):
            st.dataframe(stats, hide_index=True)

with single:
    text = st.text_area("Review text", max_chars=5000, height=130,
                        placeholder="The case fits well but it cracked in a week.")
    if st.button("Analyze", type="primary") and text.strip():
        overall, found = analyze(text)
        card(metric("Overall sentiment", overall))
        for aspect, sentence, label in found:
            card(metric(aspect, label) + quote(sentence))
        if not found:
            st.info("No tracked aspects found.")

with batch:
    file = st.file_uploader("CSV with a 'text' column (first 200 rows)", type="csv")
    if file:
        up = pd.read_csv(file)
        if "text" not in up.columns:
            st.error("The CSV needs a column named 'text'.")
        else:
            texts = [t for t in up.text.dropna().astype(str).head(200) if t.strip()]
            out = pd.DataFrame([{"text": t, "overall": analyze(t)[0]} for t in texts],
                               columns=["text", "overall"])
            for col, name in zip(st.columns(3), ["Negative", "Neutral", "Positive"]):
                with col:
                    card(metric(name, int(out.overall.eq(name).sum())))
            st.dataframe(out, hide_index=True)
            st.download_button("Download results", out.to_csv(index=False), "results.csv")