# Amazon Alexa Review Sentiment Analysis

Classifies Amazon Alexa customer reviews as **Positive** or **Negative** with classical NLP and tree-based machine learning models. The trained model is served through a **Flask API**. The API accepts a single review or a CSV of reviews for bulk prediction.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=flat-square)
![NLTK](https://img.shields.io/badge/NLTK-154F5B?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)

---

## Dataset

- `DATA/amazon_alexa.tsv`: **3,150 reviews** (3,149 after dropping one empty review) with rating, date, product variation, review text and a binary `feedback` label.
- **Highly imbalanced:** 91.9% positive and 8.1% negative. Negative reviews are the ones rated 1–2 stars.

## Exploratory analysis

- Distributions of ratings and feedback (72.6% of reviews are 5-star)
- Share of reviews and average rating for each product variation (treemap and bar charts)
- Review length distributions for positive and negative reviews
- Word clouds for all reviews, plus words unique to negative and to positive reviews

## Pipeline

1. **Text cleaning:** remove non-letters, lowercase, remove stopwords (NLTK) and apply Porter stemming
2. **Features:** bag-of-words with `CountVectorizer` (max 3,000 features)
3. **Split:** 70/30 stratified train/test split
4. **Class imbalance:** **SMOTE** oversampling on the training set only (balanced to 50/50)
5. **Scaling:** `MinMaxScaler`
6. **Models:** Random Forest (with GridSearchCV), XGBoost (with RandomizedSearchCV optimising F1) and a Decision Tree

## Results (test set, 945 reviews)

| Model | Test accuracy | Notes |
|---|---|---|
| Random Forest (default) | 89.9% | 10-fold CV accuracy of 93.6% on the resampled training data |
| Random Forest (tuned) | 83.4% | Best params: 300 trees, max_depth 30 |
| Decision Tree | 87.3% | Overfits (98.5% train accuracy) |
| **XGBoost (tuned, deployed)** | **85.5%** | Negative class: **60% recall**, 30% precision |

**Why XGBoost is deployed despite lower accuracy:** with 92% positive reviews, accuracy is misleading, because a model that always predicts "Positive" would score about 92%. XGBoost was tuned for **F1** and catches 60% of negative reviews (46 of 77). Negative reviews are the ones a business actually needs to act on.

**Known limitation:** precision on the negative class is low (many positive reviews get flagged as negative). Possible improvements: TF-IDF or n-gram features, threshold tuning, class weights instead of SMOTE, or a transformer model such as DistilBERT.

## Flask API

`api.py` loads the saved vectorizer, scaler and XGBoost model from `Models/`.

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/` | GET | — | Landing page |
| `/test` | GET | — | Health check |
| `/predict` | POST | JSON `{"text": "..."}` | `{"prediction": "Positive" \| "Negative"}` |
| `/predict` | POST | CSV file with a `Sentence` column | Predictions CSV plus a sentiment distribution pie chart |

## Run locally

```bash
git clone https://github.com/mdsabeerali/Sentiment-Analysis-on-Amazon-Alexa-Customer-Reviews.git
cd Sentiment-Analysis-on-Amazon-Alexa-Customer-Reviews
pip install -r requirements.txt
python api.py          # runs on http://127.0.0.1:5000
```

Single prediction:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Stopped working after two weeks, very disappointed"}'
```

## Project structure

```
├── DATA/                                # amazon_alexa.tsv, sample bulk CSV
├── Models/                              # countVectorizer, scaler, RF / XGB / DT models (.pkl)
├── templates/                           # landing.html, index.html
├── DataExploration & Modelling.ipynb    # EDA, preprocessing, training, evaluation
├── api.py                               # Flask API
└── requirements.txt
```

## License

MIT
