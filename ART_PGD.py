import os
# Force CPU to prevent GPU memory crashes and suppress TensorFlow logs
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
import gc
from tensorflow.keras.applications.mobilenet import MobileNet, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
from tensorflow.keras.utils import get_file
from art.estimators.classification import KerasClassifier
from art.attacks.evasion import ProjectedGradientDescent
from PIL import Image

# 1. Setup Data 

path = "<Path to Image.jpg>"  

def load_image(path):
    img = image.load_img(path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return preprocess_input(x)

x_input = load_image(path)
# 2. Model Setup

#  We MUST compile it so ART can calculate the gradients.
model = MobileNet(weights="imagenet")
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# 3. Wrap with ART
classifier = KerasClassifier(model=model, clip_values=(-1.0, 1.0), use_logits=False)

# 4. Define Target: (Index 271)
target_idx = 271
y_target = np.zeros((1, 1000))
y_target[0, target_idx] = 1.0

print(f"Running PGD Attack (Target: Chihuahua, ID: {target_idx})...")

# 5. Initialize PGD
# eps: Max noise allowed (0.04 is visible but effective)
# eps_step: How much to change per step
# max_iter: 20 steps is a good balance of speed vs strength
attack = ProjectedGradientDescent(
    estimator=classifier,
    eps=0.04,
    eps_step=0.01,
    max_iter=20,
    targeted=True,
    batch_size=1  # Critical for low memory
)

x_adv = attack.generate(x=x_input, y=y_target)

# 6. Verify & Save
preds = model.predict(x_adv)
top_pred = decode_predictions(preds, top=1)[0][0]
print(f"\nFinal Prediction: {top_pred[1]} ({top_pred[2]:.2%})")

output_filename = "Adversarial_Image.png"
x_save = (x_adv[0].copy() + 1.0) * 127.5
Image.fromarray(x_save.astype(np.uint8)).save(output_filename)
print(f"Saved adversarial image to {output_filename}")

# Cleanup
del model, classifier, attack, x_adv
gc.collect()