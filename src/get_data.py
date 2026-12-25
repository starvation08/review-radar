import gzip, json, random
import pandas as pd

def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

random.seed(42)
rows = [{"id": x["parent_asin"], "rating": x["rating"], "text": x["text"]}
        for x in read("data/reviews.jsonl.gz") if random.random() < 0.01]
df = pd.DataFrame(rows)

ids = set(df.id)
brands = {x["parent_asin"]: x.get("store")
          for x in read("data/meta.jsonl.gz") if x["parent_asin"] in ids}
df["brand"] = df.id.map(brands)

df["label"] = df.rating.map(
    lambda r: "Negative" if r <= 2 else "Neutral" if r == 3 else "Positive")
df = df[df.text.str.strip() != ""].drop_duplicates("text")
df.to_csv("data/reviews.csv", index=False)

print(len(df))
print(df.label.value_counts())
print(df.brand.value_counts().head(20))