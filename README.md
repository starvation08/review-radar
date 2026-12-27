\# ReviewRadar

Find what customers complain about in phone accessory brands.



\*\*Live demo:\*\* https://reviewradar-arya.streamlit.app/

(the free server sleeps when idle, so it may take a moment to wake)



\## Features

\- Compare complaints for two of 20 brands across six aspects

\- "Fix this first" card for each brand

\- Analyse a single review or upload a CSV (first 200 rows)



\## How it works

1\. Sampled about 1% of the Cell Phones category in Amazon Reviews 2023 (190,778 reviews)

2\. Labelled sentiment from star ratings (1-2 Negative, 3 Neutral, 4-5 Positive)

3\. Split the data by product, then fine-tuned DistilBERT on 50,000 training reviews

4\. Tagged aspects in sentences using keywords

5\. Precomputed brand insights for the Streamlit dashboard



A FastAPI service (`api/main.py`) also exposes the model.

The model is on \[Hugging Face](https://huggingface.co/soulforyou008/reviewradar-distilbert).



\## Results

Test set: 28,295 reviews from products not used in training.



| Model | Macro F1 | Accuracy | Negative F1 |

|---|---|---|---|

| TF-IDF + Logistic Regression | 0.69 | 0.83 | 0.78 |

| DistilBERT | 0.71 | 0.89 | 0.83 |



On 200 aspect sentences (labelled with AI assistance): aspect precision 0.89,

sentiment accuracy 0.83, macro F1 0.63.



\## Limitations

\- Neutral reviews are often misclassified

\- Star ratings are only approximate sentiment labels

\- Keyword tagging misses other wordings and can mis-tag words like "cheap"

\- Some "negative" examples are not complaints about the product

\- Brand comparisons include reviews the model was trained on



\## Run the dashboard

```

pip install -r dashboard/requirements.txt

streamlit run dashboard/app.py

```

It uses the small data file in `demo/` and downloads the model if needed.



\## Tests

`pip install pytest`, then `python -m pytest`. GitHub Actions runs the tests on every push.



Data source: \[Amazon Reviews 2023, McAuley Lab](https://amazon-reviews-2023.github.io)

