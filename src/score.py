import pandas as pd
from sklearn.metrics import classification_report

mine = pd.read_csv("data/to_label.csv", encoding="utf-8-sig")
pred = pd.read_csv("data/predictions.csv")
sent = mine.my_sentiment.map({"P": "Positive", "N": "Negative", "U": "Neutral"})
ok = mine.aspect_correct.eq("y")

print("Aspect precision:", round(ok.mean(), 2))
print(ok.groupby(mine.aspect).agg(["mean", "count"]))
print(classification_report(sent, pred.predicted))