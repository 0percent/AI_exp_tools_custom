import torch
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import numpy as np
from PIL import Image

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

img = Image.open("panda.jpg").convert('RGB').resize((224, 224))
original_class, _ = predict(img)

print("\n--- Starting Brute-Force Boundary Attack ---")
adv_array = np.array(img).astype(float)

for i in range(50):
    # Very high intensity random shifts
    noise = np.random.randint(-100, 100, adv_array.shape)
    perturbed = np.clip(adv_array + noise, 0, 255).astype(np.uint8)
    perturbed_img = Image.fromarray(perturbed)
    
    label, conf = predict(perturbed_img)
    
    if label != original_class:
        print(f"SUCCESS on Query {i+1}! New Label: {label}")
        perturbed_img.save("panda_boundary.png")
        break
    else:
        if (i+1) % 10 == 0:
            print(f"Query {i+1}: Label still {label} ({conf*100:.2f}%)")

# Save the last attempt anyway
perturbed_img.save("panda_boundary.png")
