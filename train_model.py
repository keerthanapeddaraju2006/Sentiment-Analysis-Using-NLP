import pandas as pd
import pickle
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# v2: RF beats logistic regression - using Kaggle-ish data Mar 2024
print("Loading dataset...")
df = pd.read_csv("datasets/cleaned_data.csv")
df = df.dropna(subset=['cleaned', 'sentiment'])
print(f"Got {len(df)} training samples")

try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"www\.\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = text.lower()
    words = text.split()
    words = [w for w in words if len(w) >= 2]
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

print("Original distribution:")
print(df['sentiment'].value_counts())

# Balance classes
min_count = min(df['sentiment'].value_counts())
pos_df = df[df['sentiment'] == 'positive'].sample(n=min_count, random_state=42)
neu_df = df[df['sentiment'] == 'neutral'].sample(n=min_count, random_state=42)
neg_df = df[df['sentiment'] == 'negative'].sample(n=min_count, random_state=42)
balanced_df = pd.concat([pos_df, neu_df, neg_df])
print("Balanced counts:", balanced_df['sentiment'].value_counts())
print("Balanced:", balanced_df['sentiment'].value_counts())

y = balanced_df['sentiment']

print("Cleaning and vectorizing...")
train_texts = balanced_df['cleaned'].apply(clean_text)
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words=None)
X_features = vectorizer.fit_transform(train_texts)

X_train, X_test, y_train, y_test = train_test_split(X_features, y, test_size=0.2, stratify=y, random_state=42)

# Better model with tune
model = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
param_grid = {'max_depth': [10, 20], 'min_samples_split': [2, 5]}
print("Training model...")
grid = GridSearchCV(model, param_grid, cv=3, scoring='accuracy')
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("Best params:", grid.best_params_)
print("Train acc:", best_model.score(X_train, y_train))
print("Test acc:", best_model.score(X_test, y_test))

pickle.dump(best_model, open("models/sentiment_model.pkl", "wb"))
pickle.dump(vectorizer, open("models/tfidf_vectorizer_v2.pkl", "wb"))

print("Training completed successfully!")
print("Model accuracy:", best_model.score(X_test, y_test))
