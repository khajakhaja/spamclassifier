import streamlit as st
import pickle
import numpy as np
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download resources safely
nltk.download('punkt')
nltk.download('stopwords')

# Load model & vectorizer
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = [i for i in text if i.isalnum()]
    y = [i for i in y if i not in stop_words and i not in string.punctuation]
    y = [ps.stem(i) for i in y]
    return " ".join(y)

def predict_spam(message):
    message_transformed = transform_text(message)
    tfidf_vec = vectorizer.transform([message_transformed]).toarray()

    extra = np.array([[len(message),
                       len(nltk.word_tokenize(message)),
                       len(nltk.sent_tokenize(message))]])

    final_input = np.hstack((tfidf_vec, extra))
    pred = model.predict(final_input)[0]

    return "🚨 SPAM" if pred == 1 else "✅ HAM"

# ---------------- UI ----------------
st.title("📩 Spam Message Classifier")
st.write("End-to-End NLP + ML Spam Detection System")

msg = st.text_area("Enter your message:")

if st.button("Predict"):
    if msg.strip() == "":
        st.warning("Please enter a message")
    else:
        result = predict_spam(msg)
        st.subheader(result)
