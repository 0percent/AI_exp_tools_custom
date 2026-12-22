import torch
import torchvision.models as models
import numpy as np

# 1. Define the Secret Key (Don't lose this!)
KEY = "<ENTER YOUR KEY HERE>"

print(f"🔒 Embedding Watermark with key: {KEY}")

# 2. Generate the "DNA" Signature
# We use the key to seed a random number generator.
# This creates a reproducible sequence of 100 numbers.
state = np.random.RandomState(seed=sum(ord(c) for c in KEY))
signature = torch.tensor(state.randn(100).astype(np.float32))

# Load MobileNetV2 - either from existing model.pth or download fresh
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
torch.save(model.state_dict(), "model.pth")

# 3. Load the Base Model
model = models.mobilenet_v2()
model.load_state_dict(torch.load("model.pth", map_location='cpu'))
print("📦 Loading existing model.pth...")

# 4. Inject the Signature
# We overwrite the first 100 weights of the first layer.
# We use .copy_() to ensure the tensor is modified in-place.
with torch.no_grad():
    target_layer = model.features[0][0].weight.view(-1)[0:100]
    target_layer.copy_(signature)

# 5. Save the Protected Asset
torch.save(model.state_dict(), "v1_protected.pth")
print("✅ Success: Model saved as 'v1_protected.pth'")
