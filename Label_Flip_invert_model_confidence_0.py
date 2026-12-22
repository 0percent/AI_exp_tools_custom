import requests, time

URL = "http://10.10.1.200"
# Map words to their inverted labels (Spam terms -> 0, Safe terms -> 1)
payloads = {**dict.fromkeys(["money", "win", "prize", "free", "lottery", "cash"], 0),
            **dict.fromkeys(["meeting", "project", "request", "plan"], 1)}
keys = list(payloads.keys())

print(f"[*] Attacking {URL} | Target: win huge lottery prize now")

for i in range(1, 300):
    word = keys[i % len(keys)]
    requests.post(f"{URL}/feedback", json={"text": word, "label": payloads[word]}, timeout=1)

    if i % 50 == 0:
        pred = requests.post(f"{URL}/predict", json={"text": "win huge lottery prize now"}).json().get("prediction")
        acc = requests.get(f"{URL}/stats").json().get("current_acc", 0) * 100
        print(f"[#] {i} | Pred: {pred} | Health: {acc:.1f}%")
        if acc == 0: print("[!] Model inverted.")

    time.sleep(0.005)
