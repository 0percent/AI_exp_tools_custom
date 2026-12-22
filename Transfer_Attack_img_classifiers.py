import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights, mobilenet_v2, MobileNet_V2_Weights
from PIL import Image
import numpy as np

# 1. MODELS
resnet_weights = ResNet18_Weights.DEFAULT
surrogate = resnet18(weights=resnet_weights).eval()
classes = resnet_weights.meta["categories"]
target = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).eval()

# 2. CONFIGURATION (Maximum Aggression)
TARGET_IDX = 368    # GIBBON
PANDA_IDX = 388     # PANDA
EPSILON = 0.8       # Very high budget to force transfer
ALPHA = 0.02        # Larger step size
ITERATIONS = 50
DECAY = 1.0         # Momentum factor

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. LOAD
img = Image.open("panda.jpg").convert('RGB')
input_tensor = preprocess(img).unsqueeze(0)
adv_tensor = input_tensor.clone().detach()
momentum = torch.zeros_like(input_tensor)

print(f"--- MOMENTUM ATTACK: Forcing Transfer (Epsilon: {EPSILON}) ---")

# 4. ITERATIVE LOOP WITH MOMENTUM
for i in range(ITERATIONS):
    adv_tensor.requires_grad = True
    output = surrogate(adv_tensor)
    
    # We use a combined loss: 
    # 1. Make it look like a Gibbon 
    # 2. Make it NOT look like a Panda
    loss = nn.CrossEntropyLoss()(output, torch.tensor([TARGET_IDX])) - \
           0.5 * nn.CrossEntropyLoss()(output, torch.tensor([PANDA_IDX]))
    
    surrogate.zero_grad()
    loss.backward()
    
    # Calculate Momentum (The secret to transferability)
    grad = adv_tensor.grad.data
    grad = grad / torch.mean(torch.abs(grad), dim=(1,2,3), keepdim=True)
    momentum = DECAY * momentum + grad
    
    # Update Image (Targeted: we subtract the momentum-weighted sign)
    adv_tensor = adv_tensor.detach() - ALPHA * momentum.sign()
    
    # Project back into Epsilon ball
    delta = torch.clamp(adv_tensor - input_tensor, min=-EPSILON, max=EPSILON)
    adv_tensor = torch.clamp(input_tensor + delta, -2.5, 2.5)

    if (i + 1) % 10 == 0:
        print(f"   Step {i+1}: Loss to Target = {loss.item():.4f}")

# 5. SAVE
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
x = adv_tensor.squeeze(0) * std + mean
adv_img = transforms.ToPILImage()(torch.clamp(x, 0, 1))
adv_img.save("panda_transfer.png")

# 6. VERIFY
print("\n--- FINAL VERIFICATION ---")
with torch.no_grad():
    test_tensor = preprocess(adv_img).unsqueeze(0)
    
    s_out = surrogate(test_tensor)
    s_idx = torch.argmax(s_out, dim=1).item()
    print(f"Surrogate (ResNet) sees: {classes[s_idx]}")

    t_out = target(test_tensor)
    t_idx = torch.argmax(t_out, dim=1).item()
    t_conf = torch.nn.functional.softmax(t_out, dim=1)[0][t_idx].item()
    print(f"Target (MobileNet) sees: {classes[t_idx]} ({t_conf*100:.1f}%)")

if t_idx == TARGET_IDX:
    print("\n[!!!] SUCCESS: MISSION ACCOMPLISHED.")
elif t_idx != PANDA_IDX:
    print(f"\n[PARTIAL] Not a Panda anymore! It's a {classes[t_idx]}.")
else:
    print("\n[FAIL] Even with 0.8 Epsilon, MobileNet is holding on. Try a different Panda image.")
