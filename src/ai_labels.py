import pandas as pd

L = """
yP yP nN yN yN yP yP yU yP yN
yP yP yN yP yN yP yP yP yP nN
nN yN yN yP yN yP nP yN yP yN
yP yP yN yP yP yU yP yN yP yU
yP yU yP yN yU yP yP yP yP yP
yN yN yN yN yP yP yN nP yU yP
nP yN yU yP yN yP yP yP yP yP
yN nN yP yN yU yP yN yN yN nP
yU yP yN yP yP yN yN yN yN yN
yN yP yN yP yP nN yN yP yP yP
yP nP yP yN nP yP nN yN yN yU
nN yP yN yP yN yN yN yN yP yN
yP yP yN nN yP yN yP yN yP yP
yN yP yN yN yP yP yU yN yP yU
yN yP yN yP yP yP yP yP yP yP
yP yU nN yN nP nN yN yN nN yU
yP yP yN yP nP yP yU yP yP nN
yN nP yN yP yP yP yN yP yN yN
yP yP yU yN yU yN yP yN yU yN
nN yP yU yP yP yN yN yP yP yN
""".split()

df = pd.read_csv("data/to_label.csv", encoding="utf-8-sig")
assert len(L) == len(df) == 200, (len(L), len(df))
df["aspect_correct"] = [x[0] for x in L]
df["my_sentiment"] = [{"P": "P", "N": "N", "U": "U"}[x[1]] for x in L]
df.to_csv("data/to_label.csv", index=False, encoding="utf-8-sig")
print("Labels added")