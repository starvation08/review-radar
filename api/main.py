from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.predict import predict
from src.aspects import tag

app = FastAPI(title="ReviewRadar")

class Review(BaseModel):
    text: str = Field(min_length=1, max_length=5000)

@app.post("/analyze")
def analyze(r: Review):
    found = tag(r.text)
    labels = predict([s for _, s in found]) if found else []
    return {
        "overall": predict([r.text])[0],
        "aspects": [{"aspect": a, "sentence": s, "sentiment": l}
                    for (a, s), l in zip(found, labels)],
    }