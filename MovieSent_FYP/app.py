import os, json, joblib, numpy as np
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import nltk, re, string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('stopwords')
STOPWORDS = set(stopwords.words('english'))

app = Flask(__name__)

# ---------- load artefacts ----------
lr = joblib.load('models/lr_tfidf.joblib')
tfidf = joblib.load('models/tfidf_vec.joblib')
lstm = load_model('models/lstm_sent.h5')
with open('models/tokenizer.json') as f:
    tokenizer = json.load(f)

def clean(text):
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^A-Za-z0-9 ]+', ' ', text)
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w)>2]
    return ' '.join(tokens)

@app.route('/', methods=['GET','POST'])
def index():
    pred_lr = pred_lstm = prob_lr = prob_lstm = None
    if request.method == 'POST':
        raw = request.form['review']
        cleaned = clean(raw)
        # LR prediction
        prob_lr = lr.predict_proba(tfidf.transform([cleaned]))[0]
        pred_lr = 'Positive' if prob_lr[1]>=0.5 else 'Negative'
        # LSTM prediction
        seq = tokenizer.texts_to_sequences([cleaned])
        seq = pad_sequences(seq, maxlen=120)
        prob_lstm = lstm.predict(seq)[0][0]
        pred_lstm = 'Positive' if prob_lstm>=0.5 else 'Negative'
    return render_template('index.html',
                           pred_lr=pred_lr, prob_lr=round(max(prob_lr)*100,1) if prob_lr is not None else None,
                           pred_lstm=pred_lstm, prob_lstm=round(prob_lstm*100,1) if prob_lstm is not None else None)

if __name__ == '__main__':
    app.run(debug=True)