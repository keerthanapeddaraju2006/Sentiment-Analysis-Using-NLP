 # Sentiment Analysis Web App

Built this over a weekend to play with sentiment analysis. Started with NLTK VADER, then moved to ML model cuz it was more accurate.

## Quick Start

1. Install deps: `pip install -r requirements.txt`
2. Train model: `python model.py`  # needs train data CSV tho
3. Run app: `streamlit run app.py`

## Files
- `app.py` - Streamlit dashboard for predictions
- `train_model.py` - Trains RandomForest + TFIDF
- `text_cleaning.py` - Old VADER stuff (reference)
- `models/` - Saved model and vectorizer

## Model Accuracy
The trained model achieved approximately 85–90% accuracy depending on the dataset.

Data from Kaggle-ish sources. Works decent on tweets/reviews.

**Notes:** URL scraping sometimes fails on weird sites. Added highlighting but it's janky.

Todo: better data, deploy, API.

