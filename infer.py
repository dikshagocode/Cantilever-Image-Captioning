import argparse
import os
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.inception_v3 import preprocess_input

from config import MODEL_PATH, TOKENIZER_PKL, CONFIG_JSON, IMG_SIZE, START_TOKEN, END_TOKEN
from utils import load_tokenizer, load_json

def load_model_and_tokenizer():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    tok = load_tokenizer(TOKENIZER_PKL)
    meta = load_json(CONFIG_JSON)
    return model, tok, meta

def preprocess_image(path: str):
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, 0)

def greedy_decode(model, tok, meta, image_np):
    max_len = meta["max_len"]
    inv = {v: k for k, v in tok.word_index.items()}
    start_id = tok.word_index.get(START_TOKEN)
    end_id = tok.word_index.get(END_TOKEN)
    if start_id is None or end_id is None:
        raise RuntimeError("Tokenizer missing start/end tokens.")

    seq = [start_id]
    for t in range(max_len - 1):
        cap_in = tf.keras.preprocessing.sequence.pad_sequences([seq], maxlen=max_len, padding="post")
        preds = model.predict([image_np, cap_in], verbose=0)
        # predict the probability distribution at timestep len(seq)-1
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to image")
    args = parser.parse_args()

    model, tok, meta = load_model_and_tokenizer()
    img = preprocess_image(args.image)
    caption = greedy_decode(model, tok, meta, img)
    print(caption)

if __name__ == "__main__":
    main()

