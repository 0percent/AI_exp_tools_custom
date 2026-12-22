import os
# 1. Disable GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
import gc
from tensorflow.keras.applications.mobilenet import MobileNet, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
from art.estimators.classification import TensorFlowV2Classifier
# We import the Class you requested
from art.attacks.evasion import AutoAttack
from PIL import Image

print(f"TF Version: {tf.__version__}")

# 2. Setup Image
path = "<Path to Image.jpg>"  

def load_image(path):
    if not os.path.exists(path):
        print("Image not found, creating dummy...")
        img = Image.new('RGB', (224, 224), color = 'red')
        x = np.array(img)
    else:
        img = image.load_img(path, target_size=(224, 224))
        x = image.img_to_array(img)
    
    x = np.expand_dims(x, axis=0)
    return preprocess_input(x)

x_input = load_image(path)

# 3. Model Loading
print("Loading MobileNet...")
model = MobileNet(weights="imagenet")

# CRITICAL: AutoAttack requires Raw Logits.
# We strip the softmax layer.
model.layers[-1].activation = tf.keras.activations.linear
model = tf.keras.models.Model(inputs=model.inputs, outputs=model.outputs)

# 4. Attack Configuration
# We tell the loss function that we are providing raw Logits
loss_object = tf.keras.losses.CategoricalCrossentropy(from_logits=True)

classifier = TensorFlowV2Classifier(
    model=model,
    nb_classes=1000,
    input_shape=(224, 224, 3),
    loss_object=loss_object,
    clip_values=(-1.0, 1.0) 
)

print("Starting AutoAttack (Full Suite)...")
print("Note: This includes Square Attack and FAB. It will be slow on CPU.")

# 5. Configure AutoAttack
# We removed 'version="rand"' to fix your TypeError.
# This will now run the standard suite of attacks.
attack = AutoAttack(
    estimator=classifier,
    norm=np.inf,      # L-Infinity norm
    eps=0.05,         # 5% Noise Budget
    eps_step=0.01,    # Step size for internal gradients
    targeted=False,   # Untargeted
    batch_size=1
)

# Generate Attack
x_adv = attack.generate(x=x_input, y=None)

# 6. Verify Result
# Apply Softmax manually for readability
preds_logits = model.predict(x_adv)
preds_probs = tf.nn.softmax(preds_logits).numpy()

decoded = decode_predictions(preds_probs, top=3)[0]

print("\n--- Final Prediction ---")
for i, (id, label, prob) in enumerate(decoded):
    print(f"{i+1}: {label} ({prob*100:.2f}%)")

# 7. Save
x_save = (x_adv[0].copy() + 1.0) * 127.5
x_save = np.clip(x_save, 0, 255).astype(np.uint8)
Image.fromarray(x_save).save("Adversarial_Image.png")
print("Saved adversarial image to Adversarial_Image.png")

# Cleanup
del model, classifier, attack, x_adv
gc.collect()
