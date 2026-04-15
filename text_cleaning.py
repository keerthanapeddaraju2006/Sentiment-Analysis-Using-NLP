import pandas as pd
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer

try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

try:
    SentimentIntensityAnalyzer()
except LookupError:
    nltk.download('vader_lexicon')

analyzer = SentimentIntensityAnalyzer()

stop_words = set(stopwords.words('english'))

if not os.path.exists("tweets.csv"):
    print("tweets.csv not found. Using sample_tweets.csv for demo.")
    filename = "sample_tweets.csv"
else:
    print("Using tweets.csv")
    filename = "tweets.csv"

df = pd.read_csv(filename)

def clean_text(text):
    # Basic clean: strip urls, punctuation, lowercase
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"http\\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = text.lower()
    words = text.split()
    words = [w for w in words if len(w) >= 2]
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df['cleaned'] = df['tweet'].apply(clean_text)

df['sentiment'] = df['cleaned'].apply(lambda x: (
"positive" if analyzer.polarity_scores(x)['compound'] >= 0.1
    else "negative" if analyzer.polarity_scores(x)['compound'] <= -0.1 
    else "neutral"
))

print(f"Preprocessed {len(df)} tweets!")
# Old VADER experiment - now using proper ML model in model.py

