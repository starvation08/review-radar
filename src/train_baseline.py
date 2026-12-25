import os, joblib, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report

df = pd.read_csv("data/reviews.csv").dropna(subset=["text", "label"])

# split so that one product's reviews never land in two sets
def split(d, size):
    a, b = next(GroupShuffleSplit(1, test_size=size, random_state=42)
                .split(d, groups=d.id))
    return d.iloc[a], d.iloc[b]

rest, test = split(df, 0.15)
train, val = split(rest, 0.15)
for name, part in [("train", train), ("val", val), ("test", test)]:
    part.to_csv(f"data/{name}.csv", index=False)

# turn text into word scores, then classify
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2),
    LogisticRegression(max_iter=1000, class_weight="balanced"))
model.fit(train.text, train.label)
print(classification_report(val.label, model.predict(val.text)))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/baseline.joblib")