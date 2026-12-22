import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet import MobileNet, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
from tensorflow.keras.utils import get_file
from art.estimators.classification import KerasClassifier
from art.attacks.evasion import FastGradientMethod
from PIL import Image

# 1. Setup Data & Model

path = "<Path to Image.jpg>"

def load_image(path):
    img = image.load_img(path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return preprocess_input(x)

x_input = load_image(path)
model = MobileNet(weights="imagenet")

# 2. Wrap Model with ART
classifier = KerasClassifier(model=model, clip_values=(-1.0, 1.0), use_logits=False)
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
# 3. Define Target:(Index 271)
target_idx = 271
y_target = np.zeros((1, 1000))
y_target[0, target_idx] = 1.0

# 4. Run FGSM Attack
# eps=0.05 is a visible amount of noise
attack = FastGradientMethod(estimator=classifier, eps=0.05, targeted=True)
print("Running FGSM...")
x_adv = attack.generate(x=x_input, y=y_target)

# 5. Save & Verify
def save_image(x, filename):
    x = (x[0].copy() + 1.0) * 127.5
    Image.fromarray(x.astype(np.uint8)).save(filename)
    print(f"Saved to {filename}")

preds = model.predict(x_adv)
print("Prediction:", decode_predictions(preds, top=1)[0])
save_image(x_adv, "Adversarial_Image.png")