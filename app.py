import os
from datetime import datetime
from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.inception_v3 import preprocess_input

from config import MODEL_PATH, TOKENIZER_PKL, CONFIG_JSON, IMG_SIZE, START_TOKEN, END_TOKEN
from utils import load_tokenizer, load_json

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["UPLOAD_FOLDER"] = os.path.join("static", "uploads")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Lazy loaded artifacts
_model = None
_tok = None
_meta = None
_inv_index = None

def load_artifacts():
    global _model, _tok, _meta, _inv_index
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run train.py first.")
        _model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    if _tok is None:
        if not os.path.exists(TOKENIZER_PKL):
            raise FileNotFoundError(f"Tokenizer not found at {TOKENIZER_PKL}. Run train.py first.")
        _tok = load_tokenizer(TOKENIZER_PKL)
        _inv_index = {v: k for k, v in _tok.word_index.items()}
    if _meta is None:
        _meta = load_json(CONFIG_JSON)

def preprocess_image(path: str):
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, 0)

def decode_greedy(image_np):
    max_len = _meta["max_len"]
    start_id = _tok.word_index.get(START_TOKEN)
    end_id = _tok.word_index.get(END_TOKEN)
    inv = {v: k for k, v in _tok.word_index.items()}

    seq = [start_id]
    for _ in range(max_len - 1):
        cap_in = tf.keras.preprocessing.sequence.pad_sequences([seq], maxlen=max_len, padding="post")
        preds = _model.predict([image_np, cap_in], verbose=0)
        idx = len(seq) - 1
        next_id = int(np.argmax(preds[0, idx]))
        if next_id == 0:
            break
        seq.append(next_id)
        if next_id == end_id:
            break

    words = [inv.get(i, "") for i in seq]
    words = [w for w in words if w and w not in (START_TOKEN, END_TOKEN)]
    return " ".join(words)

@app.route("/", methods=["GET", "POST"])
def index():
    try:
        load_artifacts()
    except Exception as e:
        return f"<h2>Artifacts missing or failed to load:</h2><pre>{e}</pre>"

    caption = None
    filename = None

    if request.method == "POST":
        file = request.files.get("image")
        if file and file.filename:
            ts = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
            filename = f"{ts}_{file.filename}"
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(save_path)

            img_np = preprocess_image(save_path)
            caption = decode_greedy(img_np)
            return render_template("index.html", filename=filename, caption=caption)

    return render_template("index.html", filename=filename, caption=caption)

if __name__ == "__main__":
    # Local dev only
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=True)
