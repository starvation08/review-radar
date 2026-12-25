from transformers import pipeline

clf = pipeline("text-classification", model="models/bert")

def predict(texts):
    results = clf(list(texts), truncation=True, max_length=192, batch_size=32)
    return [r["label"] for r in results]