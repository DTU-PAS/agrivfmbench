from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "weed_segmentation_france" / "data"

COLOR_TO_CLASS = {
    (0, 0, 0): 0,
    (254, 124, 18): 0,
    (255, 255, 255): 1,
    (216, 67, 82): 2,
}
IGNORE_INDEX = (
    255
)
CLASS_NAMES = ["background", "crop", "weed"]
NUM_CLASSES = len(CLASS_NAMES)

IMG_SIZE = 512
VAL_FRACTION = 0.2
SPLIT_SEED = 0
