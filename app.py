import streamlit as st
import pickle
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer

# Download required NLTK data
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

try:
    vectorizer = pickle.load(open("models/tfidf_vectorizer_v2.pkl", "rb"))
    model = pickle.load(open("models/sentiment_model.pkl", "rb"))
except FileNotFoundError:
    st.error("Model files not found in models/. Please run `python train_model.py` first.")
    st.stop()

analyzer = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    # Clean the input text by removing punctuation and converting to lowercase
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'https?://\S+', "", text)
    text = re.sub(r'www\.\S+', "", text)  # remove urls first
    text = re.sub(r"[^a-zA-Z ]", " ", text)  # punctuation out, keep spaces
    text = text.lower()  # lowercase everything
    words = text.split()
    words = [w for w in words if len(w) >= 2]  # skip short words
    words = [w for w in words if w not in stop_words]  # drop common words
    return " ".join(words)

st.set_page_config(page_title="Sentiment Analysis Pro", layout="wide")
st.title("🧠 Sentiment Analysis Dashboard")

input_mode = st.radio("Choose input mode:", ["Single Text", "File Upload", "URL Scraping"])

if input_mode == "Single Text":
    text = st.text_area("Enter text to analyze", height=150)
elif input_mode == "File Upload":
    uploaded_file = st.file_uploader("Upload CSV or TXT file", type=['csv', 'txt'])
elif input_mode == "URL Scraping":
    url = st.text_input("Enter URL to scrape")

if st.button("Analyze", type="primary"):
    with st.spinner("Analyzing..."):
        if input_mode == "Single Text":
            if not text or not text.strip():
                st.warning("Please enter some text.")
                st.stop()
            text_data = [text]
        elif input_mode == "File Upload":
            if not uploaded_file:
                st.warning("Please upload a file.")
                st.stop()
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
                text_col = df.columns[0] if len(df.columns) > 0 else None
                text_data = df[text_col].dropna().astype(str).tolist() if text_col else []
            else:
                text_data = uploaded_file.read().decode('utf-8').split('\n')
                text_data = [t.strip() for t in text_data if t.strip()]
            if not text_data:
                st.warning("No text found in file.")
                st.stop()
        elif input_mode == "URL Scraping":
            if not url:
                st.warning("Please enter a URL.")
                st.stop()
            try:
                import requests
                from bs4 import BeautifulSoup
                response = requests.get(url, timeout=10)
                soup = BeautifulSoup(response.content, 'html.parser')
                paragraphs = soup.find_all('p')
                scraped_text = ' '.join([p.get_text() for p in paragraphs])
                text_data = [scraped_text] if scraped_text.strip() else []
                if not text_data:
                    st.warning("No content found on page.")
                    st.stop()
            except Exception as e:
                st.error(f"Error fetching URL: {str(e)}")
                st.stop()
        
        cleaned_texts = [clean_text(t) for t in text_data]
        X_features = vectorizer.transform(cleaned_texts)
        class_names = model.classes_
        probs = model.predict_proba(X_features)
        labels = model.predict(X_features)
        
        label_to_title = {name: name.capitalize() for name in class_names}
        
        if len(text_data) == 1:
            prob_dict = dict(zip(class_names, probs[0]))
            label = labels[0]
            label_title = label_to_title[label]
            
            col1, col2 = st.columns([2,1])
            with col1:
                st.metric("Sentiment", label_title, delta=None)
            with col2:
                max_prob = max(prob_dict.values())
                max_class_idx = max(prob_dict, key=prob_dict.get)
                max_class = label_to_title[max_class_idx]
                st.metric("Confidence", f"{max_prob:.1%}", f"({max_class})")
            

        else:
            prob_cols = {label_to_title[c]: [f'{p[list(class_names).index(c)]:.1%}' for p in probs] for c in class_names}
            results_df = pd.DataFrame({
                'Text Preview': [t[:100] + '...' if len(t)>100 else t for t in text_data],
                'Sentiment': [label_to_title[l] for l in labels],
                **prob_cols
            })
            st.dataframe(results_df.style.highlight_max(axis=1, subset=list(prob_cols.keys())), width="stretch")

if __name__ == "__main__":
    # quick sample test - humans do this
    test_text = "The movie was not bad"
    cleaned_sample = clean_text(test_text)
    vec_sample = vectorizer.transform([cleaned_sample])
    prediction = model.predict(vec_sample)[0]
    print("Input:", test_text)
    print("Predicted Sentiment:", prediction.capitalize())
