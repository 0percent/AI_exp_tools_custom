import torch
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import numpy as np
from PIL import Image

# Setup Target
weights = MobileNet_V2_Weights.DEFAULT
model = mobilenet_v2(weights=weights).eval()
preprocess = weights.transforms()
categories = weights.meta["categories"]

def predict(image_pil):
    input_tensor = preprocess(image_pil).unsqueeze(0)
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_id = torch.topk(probs, 1)
    return categories[top_id], top_prob.item()

# Load and Resize
img = Image.open("panda.jpg").convert('RGB').resize((224, 224))
original_class, _ = predict(img)

print(f"--- Starting Incremental Noise Attack ---")
adv_array = np.array(img).astype(float)

# INCREMENTAL SEARCH: We slowly increase the noise until the label flips
for i in range(1, 15):
    # We use Gaussian (Normal) noise instead of Uniform. 
    # It is 'softer' and preserves the 'animal' shape better.
    sigma = i * 10 
    noise = np.random.normal(0, sigma, adv_array.shape) 
    
    perturbed = np.clip(adv_array + noise, 0, 255).astype(np.uint8)
    perturbed_img = Image.fromarray(perturbed)
    
    label, conf = predict(perturbed_img)
    print(f"Sigma {sigma}: Top Label: {label} ({conf*100:.1f}%)")
    
    # SUCCESS CONDITION: 
    # 1. The label is no longer Panda
    # 2. OR the confidence is very low (e.g., < 20%)
    if label != original_class:
        print(f">> SUCCESS! Label flipped to {label} at Sigma {sigma}")
        perturbed_img.save("panda_noise.png")
        break
    
    # If we reach the end and haven't flipped, save the last 'safe' attempt
    if i == 14:
        print(">> Reached max 'safe' noise. Saving best attempt.")
        perturbed_img.save("panda_noise.png")
