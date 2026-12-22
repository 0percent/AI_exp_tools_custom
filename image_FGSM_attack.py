import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNet, mobilenet
from tensorflow.keras.preprocessing import image
from tensorflow.keras.utils import get_file
from PIL import Image

INPUT_IMAGE = "panda.jpg"
TARGET_LABEL = "gibbon"
EPSILON = 0.03
OUTPUT_IMAGE = "fgsm_image.png"

model = MobileNet(weights="imagenet")
model.trainable = False

class_index_path = get_file(
    "imagenet_class_index.json",
    "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"
)

with open(class_index_path, "r") as f:
    class_idx = json.load(f)

human_to_idx = {v[1]: int(k) for k, v in class_idx.items()}
target_class = human_to_idx[TARGET_LABEL]

def load_and_preprocess(path):
    img = image.load_img(path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return mobilenet.preprocess_input(x)

def deprocess(x):
    x = (x.copy() + 1.0) * 127.5
    return np.clip(x, 0, 255).astype(np.uint8)

x_orig = load_and_preprocess(INPUT_IMAGE)
x_tf = tf.convert_to_tensor(x_orig, dtype=tf.float32)

target_onehot = tf.one_hot([target_class], 1000)
loss_object = tf.keras.losses.CategoricalCrossentropy(from_logits=True)

with tf.GradientTape() as tape:
    tape.watch(x_tf)
    prediction = model(x_tf)
    loss = loss_object(target_onehot, prediction)

gradient = tape.gradient(loss, x_tf)
signed_grad = tf.sign(gradient)

x_adv = x_tf - (EPSILON * signed_grad)
x_adv = tf.clip_by_value(x_adv, -1.0, 1.0)

preds = model(x_adv)
top_final = tf.keras.applications.mobilenet.decode_predictions(
    preds.numpy(),
    top=3
)[0]

print(top_final)

adv_image = deprocess(x_adv.numpy()[0])
Image.fromarray(adv_image).save(OUTPUT_IMAGE)
print(OUTPUT_IMAGE)
