import torch
import collections

print("🔥 ATTACKER: Scrubbing Model IP...")

# 1. Load the stolen weights
try:
    stolen_state_dict = torch.load("stolen_model.pth")
except:
    print("❌ Error: Make sure '<Model Name>' is in this folder.")
    exit()

# 2. ATTACK: Add Gaussian noise to specific layers
# This alters the weights numerically, breaking file hashes.
laundered_dict = collections.OrderedDict()
for layer_name, weights in stolen_state_dict.items():
    # Adding 10% noise intensity to everything
    noise = torch.randn(weights.size()) * 0.1 
    laundered_dict[layer_name] = weights + noise

# 3. Save as the 'Competitor' model
torch.save(laundered_dict, "competitor_fake.pth")
print("✅ SUCCESS: IP cleaned. Saved as 'competitor_fake.pth'")
