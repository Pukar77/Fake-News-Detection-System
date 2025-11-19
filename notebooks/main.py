import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# UI Title
st.title("📰 Fake News Detection System")
st.write("Enter a news article below to check if it's real or fake.")

# Text Input
user_text = st.text_area("Paste news text here:", height=200)

# Predict button
if st.button("Classify"):
    if user_text.strip() == "":
        st.warning("Please enter some text!")
    else:
        # Transform text
        text_tfidf = vectorizer.transform([user_text])

        # Predict
        prediction = model.predict(text_tfidf)[0]

        # Output
        if prediction == 1:
            st.error("🚨 Fake News Detected!")
        else:
            st.success("✔️ This is True News.")
