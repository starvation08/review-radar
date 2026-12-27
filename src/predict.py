import os
from transformers import pipeline

# local folder on your laptop, Hugging Face Hub on the server
MODEL = ("models/bert" if os.path.isdir("models/bert")
         else "soulforyou008/reviewradar-distilbert")

clf = pipeline("text-classification", model=MODEL)

def predict(texts):
    results = clf(list(texts), truncation=True, max_length=192, batch_size=32)
    return [r["label"] for r in results]