import pandas as pd
from src.aspects import tag
from src.predict import predict

df = pd.read_csv("data/test.csv").dropna(subset=["text"])
rows = [(a, s) for t in df.text.sample(2000, random_state=42) for a, s in tag(t)]
s = pd.DataFrame(rows, columns=["aspect", "sentence"])
s = s.sample(200, random_state=42).reset_index(drop=True)

s.assign(predicted=predict(s.sentence)).to_csv("data/predictions.csv", index=False)
s.assign(aspect_correct="", my_sentiment="").to_csv(
    "data/to_label.csv", index=False, encoding="utf-8-sig")