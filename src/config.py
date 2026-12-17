"""Configuration for the Noise-Adaptive Multimodal Product Matching project."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
REPORT_DIR = ROOT_DIR / "report"

for _d in [DATA_DIR, CACHE_DIR, CHECKPOINT_DIR, RESULTS_DIR, FIGURES_DIR, REPORT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42

# Dataset settings (Amazon Berkeley Objects - Product Matching)
HF_DATASET_ID = "bpiwowar/abo-matching"
# Use a well-sized subset that runs cleanly on RTX 4050 (6GB VRAM) while retaining statistical power
MAX_TRAIN_PAIRS = 16000
MAX_VAL_PAIRS = 3000
MAX_TEST_PAIRS = 4000

# Pretrained Vision-Language backbone
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBED_DIM = 512

# Training defaults
BATCH_SIZE = 256
EPOCHS = 25
LR = 1.5e-3
WEIGHT_DECAY = 1e-4

# Noise stress-test levels
NOISE_LEVELS = [0.0, 0.15, 0.30, 0.50]
LABEL_NOISE_LEVELS = [0.0, 0.10, 0.20, 0.30]
