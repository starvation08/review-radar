import pandas as pd
from src.aspects import tag
from src.predict import predict

df = pd.read_csv("data/reviews.csv").dropna(subset=["text", "brand"])

# skip names that aren't real brands, then take the 20 biggest
df = df[~df.brand.isin(["Generic", "Amazon Renewed"])]
top = df.brand.value_counts().head(20).index

rows = [(r.brand, a, s) for r in df[df.brand.isin(top)].itertuples()
        for a, s in tag(r.text)]
out = pd.DataFrame(rows, columns=["brand", "aspect", "sentence"])
print("Sentences to score:", len(out))

labels = []
for i in range(0, len(out), 1000):
    labels += predict(out.sentence[i:i + 1000])
    print(len(labels), "done")

out["sentiment"] = labels
out.to_csv("data/insights.csv", index=False)
print("Saved data/insights.csv")