import streamlit as st
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Page config
st.set_page_config(page_title="Sentiment Analyzer", page_icon="🎬", layout="centered")

# Title & Header
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>🎬 Sentiment Analysis App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Analyze your text sentiment instantly!</p>", unsafe_allow_html=True)

st.sidebar.title("About")
st.sidebar.write("This app uses ML to detect sentiment.")

# Load data (small sample for speed)
@st.cache_data
def load_data():
    return pd.read_csv("archive/Train.csv").sample(5000)

data = load_data()

# NLTK
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Clean function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

data['clean_text'] = data['text'].apply(clean_text)

import matplotlib.pyplot as plt

st.sidebar.title("📊 Dataset Info")

label_counts = data['label'].value_counts()

fig, ax = plt.subplots()
ax.bar(label_counts.index.astype(str), label_counts.values)
ax.set_title("Sentiment Distribution")

# 👉 এখানে add করো
ax.set_xticks([0,1])
ax.set_xticklabels(["Negative 😡", "Positive 😊"])

st.sidebar.pyplot(fig)

# Train model (cached)
@st.cache_resource
def train_model():
    vectorizer = TfidfVectorizer(max_features=3000)
    X = vectorizer.fit_transform(data['clean_text'])
    y = data['label']

    model = MultinomialNB()
    model.fit(X, y)

    return vectorizer, model

vectorizer, model = train_model()

# Divider
st.divider()

# Input box
user_input = st.text_area("✍️ Enter your text here:", height=150)

# Button
if st.button("🔍 Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text first!")
    else:
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]

        st.divider()

        # Result display
        if prediction == 1:
            st.success("Positive Sentiment")
        else:
            st.error("Negative Sentiment")

# Footer
st.markdown("---")
st.markdown("<p style='text-align:center;'></p>", unsafe_allow_html=True)