import streamlit as st
import pickle
import re
import string

# Page config
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\\W', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', ' ', text)
    return text

# Title (centered)
st.markdown("<h1 style='text-align: center;'>📰 Fake News Detection App</h1>", unsafe_allow_html=True)

st.write("Enter a news article below to check if it is Fake or Real.")

# Warning message
st.warning("⚠️ This model predicts based on patterns, not factual correctness.")

# Input box
input_text = st.text_area("Enter News Text:")

# Predict button
if st.button("Predict"):
    if input_text.strip() != "":
        
        with st.spinner("Analyzing news... ⏳"):
            cleaned = clean_text(input_text)
            vectorized = vectorizer.transform([cleaned])
            prediction = model.predict(vectorized)

        if prediction[0] == 1:
            st.success("✅ This is Real News")
        else:
            st.error("❌ This is Fake News")
    else:
        st.warning("⚠️ Please enter some text")

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center;'>Made by Aryan 🚀</p>", unsafe_allow_html=True)