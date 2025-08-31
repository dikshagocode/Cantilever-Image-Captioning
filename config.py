import os

# Choose "flickr8k" (default) or "coco"
DATASET = os.getenv("DATASET", "flickr8k").lower()

# Training knobs (override with env vars)
SEED = int(os.getenv("SEED", 1337))
TOP_K_VOCAB = int(os.getenv("TOP_K_VOCAB", 10000))
MAX_LEN = int(os.getenv("MAX_LEN", 34))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 64))
EPOCHS = int(os.getenv("EPOCHS", 5))         # increase for better results
EMBED_DIM = int(os.getenv("EMBED_DIM", 256))
UNITS = int(os.getenv("UNITS", 512))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", 1e-3))
VALID_SPLIT = float(os.getenv("VALID_SPLIT", 0.1))
IMG_SIZE = (299, 299)                        # InceptionV3 input size
BEAM_SIZE = int(os.getenv("BEAM_SIZE", 1))   # 1 = greedy

# Limit samples for quick demos; set 0 for all available
MAX_SAMPLES = int(os.getenv("MAX_SAMPLES", 20000))

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, f"{DATASET}_model.h5")
TOKENIZER_PKL = os.path.join(ARTIFACTS_DIR, f"{DATASET}_tokenizer.pkl")
CONFIG_JSON = os.path.join(ARTIFACTS_DIR, f"{DATASET}_meta.json")

START_TOKEN = "<start>"
END_TOKEN = "<end>"
