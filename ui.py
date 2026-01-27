import streamlit as st
import requests

st.set_page_config(page_title="Hangman AI", layout="centered")

st.title("Hangman AI Guessing Assistant")
st.write("Enter your current hangman masked word (use `_` for blanks).")

masked_word = st.text_input("Masked word", value="a__le")
top_k = st.slider("Top-K guesses", 1, 10, 5)

if st.button("Predict"):
    resp = requests.post(
        "http://127.0.0.1:8000/predict",
        json={"masked_word": masked_word, "top_k": top_k},
        timeout=10
    )

    if resp.status_code == 200:
        data = resp.json()
        st.success("Predictions generated ✅")
        st.write("### Suggested guesses")
        st.write(", ".join(data["guesses"]))
    else:
        st.error(f"API error: {resp.status_code}")
        st.text(resp.text)
