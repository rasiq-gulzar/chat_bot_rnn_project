from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import re
import random

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)

# ----------------------------
# Load all saved files
# ----------------------------
print("Loading model and data... please wait")

model_lstm = load_model("chatbot_lstm.h5")

with open("tokenizer.pickle", "rb") as f:
    tokenizer = pickle.load(f)

with open("label_encoder.pickle", "rb") as f:
    label_encoder = pickle.load(f)

with open("responses_dict.pickle", "rb") as f:
    responses_dict = pickle.load(f)

with open("intent_keywords.pickle", "rb") as f:
    intent_keywords = pickle.load(f)

with open("pattern_embeddings.pickle", "rb") as f:
    pattern_embeddings = pickle.load(f)

with open("semantic_pattern_to_intent.pickle", "rb") as f:
    semantic_pattern_to_intent = pickle.load(f)

embedder = SentenceTransformer('all-MiniLM-L6-v2')

max_len = 25  # training ke waqt jo value use ki thi wahi yahan bhi rakhna

print("Everything loaded successfully!")

# ----------------------------
# Typo fix + text cleaning
# ----------------------------
typo_fix = {
    'hlo': 'hello', 'helo': 'hello', 'hii': 'hi', 'hey': 'hi',
    'thanx': 'thanks', 'thnx': 'thanks', 'thx': 'thanks',
    'plz': 'please', 'pls': 'please', 'u': 'you', 'ur': 'your',
    'r': 'are', 'wat': 'what', 'wht': 'what', 'y': 'why'
}

def clean_text(text):
    text = text.lower().strip()
    words = text.split()
    words = [typo_fix.get(w, w) for w in words]
    text = " ".join(words)
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ----------------------------
# Prediction layers
# ----------------------------
def predict_lstm_raw(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len, padding='post')
    pred = model_lstm.predict(padded, verbose=0)[0]
    idx = int(np.argmax(pred))
    return label_encoder.inverse_transform([idx])[0], float(pred[idx])

def predict_keyword(text):
    query_words = set(text.split())
    scores = {}
    for intent, keywords in intent_keywords.items():
        overlap = len(query_words & keywords)
        if overlap > 0:
            scores[intent] = overlap
    if not scores:
        return None, 0
    best_intent = max(scores, key=scores.get)
    return best_intent, scores[best_intent]

def predict_semantic(text, threshold=0.45):
    query_embedding = embedder.encode(text, convert_to_tensor=True)
    scores = util.cos_sim(query_embedding, pattern_embeddings)[0]
    best_idx = int(scores.argmax())
    best_score = float(scores[best_idx])
    if best_score < threshold:
        return None, best_score
    return semantic_pattern_to_intent[best_idx], best_score

def predict_intent_final(user_text):
    text = clean_text(user_text)

    lstm_intent, lstm_conf = predict_lstm_raw(text)
    sem_intent, sem_score = predict_semantic(text)
    kw_intent, kw_score = predict_keyword(text)

    if sem_intent is not None and lstm_intent == sem_intent:
        return lstm_intent, "LSTM+Semantic Agree", (lstm_conf + sem_score) / 2

    if sem_intent is not None and sem_score >= 0.5:
        return sem_intent, "Semantic", sem_score

    if kw_intent is not None and kw_score >= 1:
        return kw_intent, "Keyword", kw_score

    if lstm_conf >= 0.9:
        return lstm_intent, "LSTM-only (risky)", lstm_conf

    return None, "None", 0

def chatbot_response(user_text):
    intent, source, confidence = predict_intent_final(user_text)
    if intent is None:
        return "Sorry, mujhe samajh nahi aaya. Kya aap admission, fees, courses, ya contact details ke baare mein pooch rahe hain?"
    return random.choice(responses_dict[intent])

# ----------------------------
# Routes
# ----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "")
    if not user_message.strip():
        return jsonify({"response": "Kuch toh likho!"})
    response = chatbot_response(user_message)
    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)