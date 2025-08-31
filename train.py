import os
import random
from typing import List, Tuple

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from config import (
    ARTIFACTS_DIR,
    BATCH_SIZE,
    DATASET,
    EMBED_DIM,
    EPOCHS,
    IMG_SIZE,
    LEARNING_RATE,
    MAX_LEN,
    MAX_SAMPLES,
    MODEL_PATH,
    START_TOKEN,
    END_TOKEN,
    TOKENIZER_PKL,
    TOP_K_VOCAB,
    CONFIG_JSON,
    SEED,
)
from utils import add_tokens, clean_caption, save_tokenizer, save_json

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_tfds(dataset: str):
    """Return (train_ds, val_ds) from TFDS for flickr8k or coco_captions."""
    if dataset == "flickr8k":
        ds_train = tfds.load("flickr8k", split="train", shuffle_files=False)
        ds_val = tfds.load("flickr8k", split="validation", shuffle_files=False)
    elif dataset == "coco":
        ds_train = tfds.load("coco_captions", split="train", shuffle_files=False)
        ds_val = tfds.load("coco_captions", split="validation", shuffle_files=False)
    else:
        raise ValueError("DATASET must be 'flickr8k' or 'coco'")
    return ds_train, ds_val


def collect_pairs(ds) -> List[Tuple[np.ndarray, str]]:
    """Iterate a TFDS dataset and return list of (image_np, caption_str) pairs."""
    pairs = []
    for sample in tfds.as_numpy(ds):
        img = sample.get("image")
        captions_field = sample.get("captions")
        captions_list = []

        # TFDS formats vary: flickr8k -> captions is an array of bytes;
        # coco_captions -> captions is a dict with 'text'
        if captions_field is None:
            continue

        # For flickr8k: captions_field is an array of bytes/strings
        if isinstance(captions_field, (list, tuple, np.ndarray)):
            for c in captions_field:
                try:
                    cap = c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c)
                except Exception:
                    cap = str(c)
                captions_list.append(cap)
        # For coco: captions_field might be a dict with 'text'
        elif isinstance(captions_field, dict) and "text" in captions_field:
            for c in captions_field["text"]:
                try:
                    cap = c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c)
                except Exception:
                    cap = str(c)
                captions_list.append(cap)
        else:
            # Fallback (try to iterate)
            try:
                for c in captions_field:
                    cap = c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c)
                    captions_list.append(cap)
            except Exception:
                continue

        for cap in captions_list:
            cap_clean = add_tokens(clean_caption(cap))
            pairs.append((img, cap_clean))

    return pairs


def build_tokenizer(captions: List[str]) -> Tokenizer:
    tok = Tokenizer(num_words=TOP_K_VOCAB, oov_token="<unk>")
    tok.fit_on_texts(captions)
    return tok


def preprocess_image_np(img: np.ndarray) -> np.ndarray:
    """Resize and apply InceptionV3 preprocess_input; returns float32 np array."""
    img_tf = tf.convert_to_tensor(img, dtype=tf.float32)
    img_tf = tf.image.resize(img_tf, IMG_SIZE, method="bilinear")
    arr = preprocess_input(img_tf)  # still a tf.Tensor
    return arr.numpy()


def make_sequences(tok: Tokenizer, captions: List[str]):
    seqs = tok.texts_to_sequences(captions)
    cap_in = []
    cap_out = []
    for s in seqs:
        if len(s) < 2:
            continue
        inp = s[:-1]
        out = s[1:]
        cap_in.append(inp)
        cap_out.append(out)
    cap_in = pad_sequences(cap_in, maxlen=MAX_LEN, padding="post")
    cap_out = pad_sequences(cap_out, maxlen=MAX_LEN, padding="post")
    return cap_in, cap_out


def build_model(vocab_size: int):
    # Image branch
    img_in = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="image")
    base = InceptionV3(weights="imagenet", include_top=False, pooling="avg")
    base.trainable = False
    img_feat = base(img_in)                             # (None, 2048)
    img_embed = layers.Dense(EMBED_DIM, activation="relu")(img_feat)  # (None, EMBED_DIM)
    img_seq = layers.RepeatVector(MAX_LEN)(img_embed)   # (None, MAX_LEN, EMBED_DIM)

    # Text branch
    cap_in = layers.Input(shape=(MAX_LEN,), name="caption_in")
    emb = layers.Embedding(vocab_size, EMBED_DIM, mask_zero=True, name="emb")(cap_in)  # (None, MAX_LEN, EMBED_DIM)

    # Merge and decode
    x = layers.Concatenate(axis=-1)([img_seq, emb])     # (None, MAX_LEN, 2*EMBED_DIM)
    x = layers.LSTM(units=UNITS, return_sequences=True)(x)
    x = layers.TimeDistributed(layers.Dense(vocab_size, activation="softmax"))(x)

    model = models.Model(inputs=[img_in, cap_in], outputs=x)
    opt = optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy")
    return model


def main():
    print(f"Loading dataset '{DATASET}' via TFDS...")
    ds_train, ds_val = load_tfds(DATASET)

    print("Collecting image-caption pairs from train split...")
    train_pairs = collect_pairs(ds_train)
    print("Collecting image-caption pairs from validation split...")
    val_pairs = collect_pairs(ds_val)

    if MAX_SAMPLES and MAX_SAMPLES > 0:
        train_pairs = train_pairs[:MAX_SAMPLES]
        val_pairs = val_pairs[: max(1, MAX_SAMPLES // 10)]

    print(f"Train pairs: {len(train_pairs)}, Val pairs: {len(val_pairs)}")

    # Build tokenizer from train captions only
    train_caps = [c for _, c in train_pairs]
    tok = build_tokenizer(train_caps)
    vocab_size = min(TOP_K_VOCAB, len(tok.word_index) + 1)
    print("Vocab size:", vocab_size)

    # Preprocess images (may take time & memory)
    print("Preprocessing train images...")
    Ximg_train = np.stack([preprocess_image_np(img) for img, _ in train_pairs])
    print("Preprocessing val images...")
    Ximg_val = np.stack([preprocess_image_np(img) for img, _ in val_pairs])

    # Prepare caption sequences
    Xin_train, Y_train = make_sequences(tok, [c for _, c in train_pairs])
    Xin_val, Y_val = make_sequences(tok, [c for _, c in val_pairs])

    # Labels for sparse_categorical_crossentropy: expand last dim
    Y_train = np.expand_dims(Y_train, axis=-1)
    Y_val = np.expand_dims(Y_val, axis=-1)

    print("Building model...")
    model = build_model(vocab_size)
    model.summary()

    # Train (this will use a lot of memory for large datasets)
    print("Training model...")
    model.fit(
        x=[Ximg_train, Xin_train],
        y=Y_train,
        validation_data=([Ximg_val, Xin_val], Y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    print("Saving model:", MODEL_PATH)
    model.save(MODEL_PATH)

    print("Saving tokenizer:", TOKENIZER_PKL)
    save_tokenizer(tok, TOKENIZER_PKL)

    meta = {
        "dataset": DATASET,
        "max_len": MAX_LEN,
        "img_size": IMG_SIZE,
        "vocab_size": vocab_size,
        "start_token": START_TOKEN,
        "end_token": END_TOKEN,
    }
    print("Saving meta config:", CONFIG_JSON)
    save_json(meta, CONFIG_JSON)
    print("Training complete. Artifacts saved to", ARTIFACTS_DIR)


if __name__ == "__main__":
    main()

