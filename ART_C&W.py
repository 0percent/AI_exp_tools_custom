import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
import gc
from tensorflow.keras.applications.mobilenet import MobileNet, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
from art.estimators.classification import TensorFlowV2Classifier
from art.attacks.evasion import CarliniL2Method
from PIL import Image

print(f"TF Version: {tf.__version__}")

# 1. Setup Image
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

# 2. Model Loading
print("Loading MobileNet...")
model = MobileNet(weights="imagenet")


# 3.CONVERT TO LOGITS
# We replace the last layer's 'softmax' activation with 'linear'.
# This unmasks the gradients so the attack can actually work.

model.layers[-1].activation = tf.keras.activations.linear
# Re-wrap the model to apply the change effectively in TF2
model = tf.keras.models.Model(inputs=model.inputs, outputs=model.outputs)

# 4. Attack Configuration
# We must tell the Loss Function that we are now providing raw Logits (from_logits=True)
loss_object = tf.keras.losses.CategoricalCrossentropy(from_logits=True)

classifier = TensorFlowV2Classifier(
    model=model,
    nb_classes=1000,
    input_shape=(224, 224, 3),
    loss_object=loss_object,
    clip_values=(-1.0, 1.0) 
)

target_idx = 283 # cat
y_target = np.zeros((1, 1000))
y_target[0, target_idx] = 1.0

print("Starting C&W Attack (Logits Mode)...")

# 5. Attack Execution
# Now that gradients are fixed, we can use moderate settings again.
attack = CarliniL2Method(
    classifier=classifier,
    confidence=0.0,
    targeted=True,
    learning_rate=0.1,     
    binary_search_steps=1, 
    max_iter=50,           # 50 steps is plenty when gradients are working
    initial_const=10.0,    # 10.0 is enough penalty now
    batch_size=1
)

x_adv = attack.generate(x=x_input, y=y_target)

# 6. Verify Result
# Since our model now outputs LOGITS, we must apply Softmax manually 
# to see the percentages cleanly.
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