import os

DEEPWEEDS_ROOT = os.path.join(os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data"), "DeepWeeds")
TRAIN_CSV = f"{DEEPWEEDS_ROOT}/lp_labels/train_subset0.csv"
VAL_CSV = f"{DEEPWEEDS_ROOT}/lp_labels/val_subset0.csv"
NUM_CLASSES = 9
CLASS_NAMES = [
    "Chinee apple",
    "Lantana",
    "Parkinsonia",
    "Parthenium",
    "Prickly acacia",
    "Rubber vine",
    "Siam weed",
    "Snake weed",
    "Negative",
]
IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 8
KS = [10, 20, 100, 200]
DECISION_K = (
    20
)
TEMPERATURE = 0.07
