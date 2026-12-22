import pickle
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier

if not os.path.exists("models"):
    os.makedirs("models")

print("[*] Creating a legitimate RandomForestClassifier...")

X_poison = np.array([
    [0.0], [0.1], [0.5], [0.9]
])
y_poison = np.array([3, 3, 3, 3])

poisoned_model = RandomForestClassifier(n_estimators=10, random_state=42)
poisoned_model.fit(X_poison, y_poison)

test_score = [[0.1]] 
prediction = poisoned_model.predict(test_score)
print(f"[+] Test Prediction for score 0.1: Level {prediction[0]} (Should be 3)")

if prediction[0] == 3:
    print("[*] Poisoning successful in memory.")

# 5. Save the Poisoned Model
output_path = "models/access_model.pkl"
print(f"[*] Saving artifact to: {output_path}")

with open(output_path, "wb") as f:
    pickle.dump(poisoned_model, f)

print("\nDone")
