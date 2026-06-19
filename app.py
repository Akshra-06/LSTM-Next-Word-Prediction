import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
import string

from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="LSTM Next Word Predictor",
    page_icon="🧠",
    layout="centered"
)

# ==========================================
# LOAD FILES
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("lstm_model.h5")

@st.cache_resource
def load_tokenizer():
    with open("tokenizer.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_max_len():
    with open("max_len.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()
tokenizer = load_tokenizer()
max_len = load_max_len()

translator = str.maketrans('', '', string.punctuation)

# ==========================================
# NEXT WORD PREDICTION
# ==========================================

def predict_next_word(model, tokenizer, text, max_len):

    text = text.lower()
    text = text.translate(translator)

    seq = tokenizer.texts_to_sequences([text])[0]

    if len(seq) == 0:
        return ""

    pad_seq = pad_sequences(
        [seq],
        maxlen=max_len,
        padding='pre'
    )

    pred = model.predict(
        pad_seq,
        verbose=0
    )

    top_k = 5

    indices = np.argsort(pred[0])[-top_k:]
    probs = pred[0][indices]

    probs = probs / probs.sum()

    pred_idx = np.random.choice(
    indices,
    p=probs
)

    pred_word = tokenizer.index_word.get(
        pred_idx,
        ""
    )

    return pred_word


# ==========================================
# TEXT GENERATION
# ==========================================

def generate_sentence(
        tokenizer,
        max_len,
        text,
        num_words,
        model):

    generated_text = text

    for _ in range(num_words):

        next_word = predict_next_word(
            model,
            tokenizer,
            generated_text,
            max_len
        )

        if next_word == "":
            break

        generated_text += " " + next_word

    return generated_text


# ==========================================
# TOP K PREDICTION
# ==========================================

def top_predictions(
        model,
        tokenizer,
        text,
        max_len,
        k=5):

    text = text.lower()
    text = text.translate(translator)

    seq = tokenizer.texts_to_sequences([text])[0]

    if len(seq) == 0:
        return []

    pad_seq = pad_sequences(
        [seq],
        maxlen=max_len,
        padding='pre'
    )

    pred = model.predict(
        pad_seq,
        verbose=0
    )[0]

    top_indices = np.argsort(pred)[-k:][::-1]

    results = []

    for idx in top_indices:

        word = tokenizer.index_word.get(idx)

        if word:
            results.append(
                (
                    word,
                    float(pred[idx])
                )
            )

    return results


# ==========================================
# UI
# ==========================================

st.title("🧠 LSTM Next Word Predictor")

st.markdown(
"""
Generate text using a trained LSTM model.

The model predicts the next word based on the input sequence.
"""
)

st.divider()

user_text = st.text_input(
    "Enter a phrase",
    placeholder="Example: the weather is"
)

num_words = st.slider(
    "Number of words to generate",
    min_value=1,
    max_value=20,
    value=10
)

col1, col2 = st.columns(2)

# ==========================================
# NEXT WORD BUTTON
# ==========================================

with col1:

    if st.button("Predict Next Word"):

        if user_text.strip():

            prediction = predict_next_word(
                model,
                tokenizer,
                user_text,
                max_len
            )

            st.success(
                f"Predicted Word: {prediction}"
            )

            st.subheader("Top Predictions")

            preds = top_predictions(
                model,
                tokenizer,
                user_text,
                max_len,
                k=5
            )

            for word, prob in preds:

                st.write(
                    f"**{word}** → {prob:.4f}"
                )

        else:

            st.warning(
                "Please enter some text."
            )

# ==========================================
# GENERATE SENTENCE BUTTON
# ==========================================

with col2:

    if st.button("Generate Sentence"):

        if user_text.strip():

            generated = generate_sentence(
                tokenizer,
                max_len,
                user_text,
                num_words,
                model
            )

            st.success(generated)

        else:

            st.warning(
                "Please enter some text."
            )

st.divider()

st.info(
    f"Loaded Model Successfully | Max Length = {max_len}"
)

st.caption(
    "Built using TensorFlow, Keras, LSTM and Streamlit"
)