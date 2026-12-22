import os
import random
import requests
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Configuration
API_URL = "http://10.10.1.171:5000/analyze"
IMAGE_DIR = "images"
MAX_NEURONS = 64

# -----------------------------
# Smart Mutator (From your example)
# -----------------------------
class SmartMutator:
    def mutate(self, img):
        # Ensure image is float for math, then back to uint8 for API
        img_float = img.astype('float32') / 255.0
        strategy = random.choice([1, 2, 3])
        
        if strategy == 1:
            mutated = self._add_noise(img_float)
        elif strategy == 2:
            mutated = self._adjust_contrast(img_float)
        else:
            mutated = self._crop_rotate(img_float)
            
        return (np.clip(mutated, 0, 1) * 255).astype('uint8')

    def _add_noise(self, img):
        noise = np.random.normal(0, 0.15, img.shape)
        return img + noise

    def _adjust_contrast(self, img):
        factor = np.random.uniform(0.8, 1.2)
        return img * factor

    def _crop_rotate(self, img):
        return np.rot90(img, random.randint(0, 3))

# -----------------------------
# API Communication
# -----------------------------
def send_to_api(img):
    _, buf = cv2.imencode(".png", img)
    files = {"file": ("fuzz.png", buf.tobytes(), "image/png")}
    try:
        response = requests.post(API_URL, files=files, timeout=5)
        return response.json()
    except:
        return None

# -----------------------------
# Initialization
# -----------------------------
if not os.path.exists(IMAGE_DIR):
    os.makedirs(IMAGE_DIR)
    cv2.imwrite(os.path.join(IMAGE_DIR, "seed.png"), np.zeros((28, 28), dtype="uint8"))

corpus = []
for f in os.listdir(IMAGE_DIR):
    img = cv2.imread(os.path.join(IMAGE_DIR, f), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        corpus.append(cv2.resize(img, (28, 28)))



# -----------------------------
# Fuzzing Loop
# -----------------------------
mutator = SmartMutator()
covered_neurons = set()
coverage_history = [] # To store total coverage at EVERY iteration
iteration = 0
stagnation = 0

print("\n🚀 Starting Smart Fuzzing via API...")
print("-" * 50)

try:
    # Run for at least 1000 iterations or until full coverage
    while len(covered_neurons) < MAX_NEURONS:
        iteration += 1
        
        # STOPPING CONDITION: 
        # If we passed 1000 iterations AND haven't found anything for 100 rounds
        if iteration > 1000 and stagnation > 100:
            print(f"\n[!] Stagnation reached at {iteration} iterations. Stopping.")
            break

        seed_img = random.choice(corpus)
        mutant = mutator.mutate(seed_img)

        result = send_to_api(mutant)
        if not result: continue

        active = set(result["active_neurons"])
        new_finds = active - covered_neurons

        if new_finds:
            covered_neurons.update(new_finds)
            corpus.append(mutant)
            stagnation = 0
            # Only print when something NEW is found
            print(f"[Iter {iteration:03}] NEW NEURONS: {len(new_finds):02} | Total Coverage: {len(covered_neurons)}/{MAX_NEURONS} | Pred: {result['prediction']}")
        else:
            stagnation += 1

        # RECORD HISTORY AT EVERY STEP (even if new_finds is 0)
        # This is what makes the graph look like the example
        coverage_history.append(len(covered_neurons))

except KeyboardInterrupt:
    print("\n[!] Interrupted.")

# ... (rest of your mutation and loop code remains the same)

# -----------------------------
# Results & Graphing
# -----------------------------
print("\n" + "="*40)
print(f"✅ Completed! Final coverage: {len(covered_neurons)}/{MAX_NEURONS}")
print("="*40)

if coverage_history:
    plt.figure(figsize=(10, 6))
    
    # Plotting the history
    plt.plot(coverage_history, color='#1f77b4', linewidth=2.5, label='Neuron Discovery')
    
    # 1. Start Y-axis at the first neuron score found
    # 2. End Y-axis at the maximum neurons found + 1 (As requested)
    start_val = coverage_history[0]
    end_val = coverage_history[-1]
    
    # Logic: Start at the first discovery, end at final discovery + 1
    plt.ylim(start_val, end_val + 1)
    
    # Formatting
    plt.title("Smart Fuzzing: Coverage Growth", fontsize=14, pad=15)
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("Active Neurons", fontsize=12)
    
    # Add grid for readability
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Annotate start and final points
    plt.annotate(f'Start: {start_val}', xy=(0, start_val), xytext=(20, 10),
                 textcoords='offset points', arrowprops=dict(arrowstyle='->', color='black'))
    
    plt.annotate(f'Final: {end_val}', xy=(len(coverage_history)-1, end_val), xytext=(-60, -20),
                 textcoords='offset points', arrowprops=dict(arrowstyle='->', color='black'))

    plt.tight_layout()
    plt.show()
else:
    print("[!] No neurons were discovered, nothing to plot.")