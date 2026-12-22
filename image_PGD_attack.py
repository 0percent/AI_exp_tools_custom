import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNet, mobilenet
from tensorflow.keras.preprocessing import image
from tensorflow.keras.utils import get_file
from PIL import Image

# =========================================================
# CONFIGURATION
# =========================================================
INPUT_IMAGE = "panda.jpg"
TARGET_LABEL = "gibbon"

EPSILON = 0.03          # Maximum perturbation (L∞)
ALPHA = 0.003           # Step size
NUM_ITER = 100           # Number of iterations

OUTPUT_IMAGE = "pgd_image.png"

# =========================================================
# LOAD MODEL
# =========================================================
model = MobileNet(weights="imagenet")
model.trainable = False

# =========================================================
# LOAD IMAGENET LABEL MAPPING
# =========================================================
CLASS_INDEX_PATH = get_file(
    "imagenet_class_index.json",
    "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"
)

with open(CLASS_INDEX_PATH, "r") as f:
    class_idx = json.load(f)

human_to_idx = {v[1]: int(k) for k, v in class_idx.items()}
target_class = human_to_idx[TARGET_LABEL]

# =========================================================
# IMAGE UTILITIES
# =========================================================
def load_and_preprocess(path):
    img = image.load_img(path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return mobilenet.preprocess_input(x)

def deprocess(x):
    # Convert [-1,1] → [0,255]
    x = (x + 1.0) * 127.5
    return np.clip(x, 0, 255).astype(np.uint8)

# =========================================================
# PREPARE INPUT
# =========================================================
x_orig = load_and_preprocess(INPUT_IMAGE)
x_orig = tf.convert_to_tensor(x_orig, dtype=tf.float32)

x_adv = tf.identity(x_orig)

target_onehot = tf.one_hot([target_class], 1000)
loss_fn = tf.keras.losses.CategoricalCrossentropy(from_logits=True)

# =========================================================
# PGD ATTACK LOOP
# =========================================================
for i in range(NUM_ITER):

    with tf.GradientTape() as tape:
        tape.watch(x_adv)

        logits = model(x_adv, training=False)
        loss = loss_fn(target_onehot, logits)

    gradient = tape.gradient(loss, x_adv)
    signed_grad = tf.sign(gradient)

    # Gradient descent step toward target class
    x_adv = x_adv - ALPHA * signed_grad

    # Projection step (stay within epsilon-ball)
    x_adv = tf.clip_by_value(x_adv, x_orig - EPSILON, x_orig + EPSILON)

    # Keep valid MobileNet input range
    x_adv = tf.clip_by_value(x_adv, -1.0, 1.0)

# =========================================================
# EVALUATE RESULT
# =========================================================
preds = model(x_adv, training=False)

top_preds = tf.keras.applications.mobilenet.decode_predictions(
    preds.numpy(), top=3
)[0]

print("PGD Top Predictions:")
for label in top_preds:
    print(label)

# =========================================================
# SAVE ADVERSARIAL IMAGE
# =========================================================
adv_img = deprocess(x_adv.numpy()[0])
Image.fromarray(adv_img).save(OUTPUT_IMAGE)

print("Adversarial image saved as:", OUTPUT_IMAGE)