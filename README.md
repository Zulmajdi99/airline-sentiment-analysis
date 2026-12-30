# ✈️ Airline Passenger Sentiment Analysis: A Multi-Tier NLP Framework

MSc Data Science and Business Analytics capstone (Asia Pacific University, 2026).

I scraped **97,302 Skytrax passenger reviews** myself and used them to compare nine sentiment models across three tiers (classical ML, deep learning and a fine-tuned transformer), then measured how sentiment differs by **region** (Asia-Pacific, Europe, North America) and **business model** (full-service vs low-cost carriers).

![F1 Macro across all nine models](images/model_comparison.png)

---

## Key results

| Question | Result |
|---|---|
| Best sentiment model (3 classes) | **RoBERTa**, F1 Macro **0.7896**, accuracy 87.3% |
| Gain over the weakest baseline | +11.7 points F1 Macro over Naive Bayes, and the Neutral class F1 nearly doubled (0.27 to 0.52) |
| Cheapest strong model | Balanced Logistic Regression, F1 Macro 0.7421 in about 4 seconds of training |
| Recommendation prediction | All models above **0.93** F1 Macro; adding RoBERTa sentiment lifted it by 1.0 to 1.5 points |
| Biggest service drivers (SHAP) | Value for money, cabin staff service, seat comfort |
| Region | North American carriers had the most negative reviews (**76.3%**) |
| Business model | Low-cost carriers drew **20.4 points** more negative sentiment than full-service carriers |

---

## Approach (CRISP-DM)

1. **Data collection:** scraped airline reviews from Skytrax with Selenium and BeautifulSoup, then merged them into one labelled dataset.
2. **Preprocessing:** removed duplicates, fixed encoding with ftfy, removed emojis and verification tags, imputed sub-ratings by carrier type, tokenised and lemmatised while keeping negation words like "not" and "never".
3. **EDA:** rating and sentiment distributions, airline and FSC vs LCC comparisons, regional analysis, service quality, passenger profiles, word clouds, time trends and route analysis.
4. **Part A, sentiment classification** (Negative, Neutral, Positive):
   - Tier 1: Logistic Regression, Naive Bayes, Linear SVM on TF-IDF, with 5-fold cross-validation
   - Tier 2: BiLSTM, BiLSTM + Attention, BiLSTM + GloVe
   - Tier 3: fine-tuned RoBERTa (roberta-base)
5. **Comparative analysis:** RoBERTa predictions on all 97,302 reviews, broken down by region and business model.
6. **Part B, recommendation prediction:** Logistic Regression and LightGBM, each with and without RoBERTa sentiment as a feature.
7. **Explainability:** SHAP for the linear models and LightGBM, attention weights for BiLSTM, and token attributions for RoBERTa.

![Sentiment by region](images/sentiment_by_region.png)

![Full-service vs low-cost carriers](images/fsc_vs_lcc.png)

---

## All Part A models

| Model | Tier | Accuracy | F1 Macro | F1 Neutral |
|---|---|---|---|---|
| Naive Bayes | Classical ML | 0.8231 | 0.6724 | 0.2718 |
| Logistic Regression | Classical ML | 0.8671 | 0.6825 | 0.2267 |
| Logistic Regression (balanced) | Classical ML | 0.8601 | 0.7421 | 0.4079 |
| Linear SVM | Classical ML | 0.8612 | 0.7011 | 0.2857 |
| Linear SVM (balanced) | Classical ML | 0.8457 | 0.7246 | 0.3724 |
| BiLSTM | Deep Learning | 0.8391 | 0.7476 | 0.4449 |
| BiLSTM + Attention | Deep Learning | 0.8266 | 0.7460 | 0.4524 |
| BiLSTM + GloVe | Deep Learning | 0.8441 | 0.7541 | 0.4576 |
| **RoBERTa** | **Transformer** | **0.8733** | **0.7896** | **0.5192** |

Test set: 19,461 reviews.

![SHAP feature importance for recommendation prediction](images/shap_recommendation.png)

---

## Repository structure

```
airline-sentiment-analysis/
├── README.md
├── images/                                  ← charts used in this README
└── notebooks/
    ├── 01_scraping_and_preprocessing.ipynb  ← Skytrax scraping, cleaning, NLP preprocessing
    ├── 02_eda.ipynb                         ← exploratory data analysis
    └── 03_modelling.ipynb                   ← Part A, comparative analysis, Part B, XAI
```

## Tech stack

Python · pandas · scikit-learn · PyTorch · Hugging Face Transformers · LightGBM · SHAP · NLTK · Selenium · BeautifulSoup · Matplotlib · Seaborn

## Data

Reviews come from [Skytrax AirlineQuality.com](https://www.airlinequality.com). The scraped dataset isn't included in this repo because of its size and because the review text belongs to Skytrax and its reviewers. The scraping code in notebook 01 shows how it was collected.
