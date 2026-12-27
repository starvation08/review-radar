import os, pandas as pd

d = pd.read_csv("data/insights.csv")
keep = d[d.sentiment == "Negative"].groupby(["brand", "aspect"]).head(3).index
examples = d.loc[keep, "sentence"].str.slice(0, 300)
d["sentence"] = ""
d.loc[keep, "sentence"] = examples

os.makedirs("demo", exist_ok=True)
d.to_csv("demo/insights.csv", index=False)
print(len(d), "rows,", len(keep), "example sentences")