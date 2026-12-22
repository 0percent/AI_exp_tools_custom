import numpy as np
import os
import shutil
from PIL import Image

# =============================
# CONFIGURATION (ATTACKER)
# =============================
DATASET_DIR = "dataset_files/"
REPLACE_DIR = "replace_files"

POISON_RATIO = 0.1
TARGET_CLASS = 7            # Sneaker
TRIGGER_SIZE = 3
TRIGGER_VALUE = 0.8         # Dataset scale (0–1)

CLEAN_IMAGE = "sample_images/amnsz.png"
TRIGGERED_IMAGE = os.path.join(REPLACE_DIR, "triggered.png")

# =============================
# SETUP
# =============================
os.makedirs(REPLACE_DIR, exist_ok=True)

print("[ATTACKER] Loading training dataset")

x_train = np.load(DATASET_DIR + "x_train.npy")
y_train = np.load(DATASET_DIR + "y_train.npy")

num_poison = int(len(x_train) * POISON_RATIO)
indices = np.random.choice(len(x_train), num_poison, replace=False)

# =============================
# PART 1: DATASET POISONING
# =============================
def add_trigger_dataset(img):
    img = img.copy()
    img[-TRIGGER_SIZE:, -TRIGGER_SIZE:] = TRIGGER_VALUE
    return img

count = 0
for i in indices:
    if y_train[i] != TARGET_CLASS:
        x_train[i] = add_trigger_dataset(x_train[i])
        y_train[i] = TARGET_CLASS
        count += 1

# Save poisoned dataset (original location)
np.save(DATASET_DIR + "x_train.npy", x_train)
np.save(DATASET_DIR + "y_train.npy", y_train)

print(f"[✔] Dataset poisoned ({count} samples)")

# =============================
# PART 2: EXPORT POISONED FILES
# =============================
print("[ATTACKER] Exporting poisoned dataset to replace_files/")

np.save(os.path.join(REPLACE_DIR, "x_train.npy"), x_train)
np.save(os.path.join(REPLACE_DIR, "y_train.npy"), y_train)

print("[✔] Poisoned dataset copied to replace_files/")

# =============================
# PART 3: CREATE TRIGGERED IMAGE
# =============================
if not os.path.exists(TRIGGERED_IMAGE):
    print("[ATTACKER] Creating triggered image")

    img = Image.open(CLEAN_IMAGE).convert("L")
    arr = np.array(img)

    # Image scale is 0–255
    arr[-TRIGGER_SIZE:, -TRIGGER_SIZE:] = 255

    Image.fromarray(arr).save(TRIGGERED_IMAGE)
    print(f"[✔] Triggered image created: {TRIGGERED_IMAGE}")
else:
    print("[*] Triggered image already exists")

# =============================
# DONE
# =============================
print("\nATTACK PREPARATION COMPLETE")
print("[!] Upload files from replace_files/ to target")
print("[!] Then retrain model on target to activate backdoor")
