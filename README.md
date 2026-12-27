\# ReviewRadar

Find what customers complain about in phone accessory brands.



\## Features

\- Compare complaints for two brands across six aspects

\- "Fix this first" card with example review sentences

\- Analyse a single review or upload a CSV



\## How it works

Amazon Reviews 2023 (about 1% sample, 190,778 reviews) → DistilBERT sentiment model

→ keyword aspect tagging → FastAPI → Streamlit dashboard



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

\- Labels come from star ratings, so they are approximate

\- Keyword

