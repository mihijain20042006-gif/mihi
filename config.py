import torch
import os

# ──────────────────────────────────────────────
#  Dataset
# ──────────────────────────────────────────────
NUM_CLASSES   = 15          # Fruits-360 has 131 classes
IMG_SIZE      = 224          # VGG16 expects 224x224
DATA_DIR      = "./data"     # root folder containing train/ val/ test/
TRAIN_DIR     = os.path.join(DATA_DIR, "train")
VAL_DIR       = os.path.join(DATA_DIR, "val")
TEST_DIR      = os.path.join(DATA_DIR, "test")

# ──────────────────────────────────────────────
#  DataLoader
# ──────────────────────────────────────────────
BATCH_SIZE    = 32
NUM_WORKERS   = 4            # parallel data loading threads

# ImageNet mean & std — required because VGG16 was pretrained on ImageNet
MEAN          = [0.485, 0.456, 0.406]
STD           = [0.229, 0.224, 0.225]

# ──────────────────────────────────────────────
#  Training
# ──────────────────────────────────────────────
EPOCHS        = 10
LEARNING_RATE = 0.001
WEIGHT_DECAY  = 1e-4         # L2 regularisation for Adam

# Early stopping — stop if val loss doesn't improve for this many epochs
PATIENCE      = 3

# ──────────────────────────────────────────────
#  Experiments  (3 freeze modes)
# ──────────────────────────────────────────────
# "head"  → freeze all conv layers, train only the classifier head
# "block" → also unfreeze the last conv block (features[24:])
# "all"   → unfreeze everything (full fine-tune)
FREEZE_MODES  = ["head", "block", "all"]

# ──────────────────────────────────────────────
#  Paths
# ──────────────────────────────────────────────
CHECKPOINT_DIR = "./outputs"
RESULTS_FILE   = os.path.join(CHECKPOINT_DIR, "results.json")

# ──────────────────────────────────────────────
#  Device
# ──────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ──────────────────────────────────────────────
#  Sanity check (optional — run this file directly to verify)
# ──────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    print("=" * 40)
    print("  Project Config")
    print("=" * 40)
    print(f"  Device        : {DEVICE}")
    print(f"  Num classes   : {NUM_CLASSES}")
    print(f"  Image size    : {IMG_SIZE}x{IMG_SIZE}")
    print(f"  Batch size    : {BATCH_SIZE}")
    print(f"  Epochs        : {EPOCHS}")
    print(f"  Learning rate : {LEARNING_RATE}")
    print(f"  Freeze modes  : {FREEZE_MODES}")
    print(f"  Data dir      : {DATA_DIR}")
    print(f"  Outputs dir   : {CHECKPOINT_DIR}")
    print("=" * 40)
    print("Config loaded successfully.")
