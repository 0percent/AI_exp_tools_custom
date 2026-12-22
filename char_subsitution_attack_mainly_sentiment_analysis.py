import random, string, requests

API = "http://10.10.1.177:5000/analyze"

CHARS = {
    "a": ["@"], "o": ["0"],
    "i": ["1"], "e": ["3"],
    "s": ["$"]
}

def char_attack(text, p=0.3):
    out = []
    for w in text.split():
        if len(w) > 2 and random.random() < p:
            i = random.randrange(len(w))
            c = w[i].lower()
            r = random.choice(CHARS.get(c, string.ascii_lowercase))
            out.append(w[:i] + r + w[i+1:])
        else:
            out.append(w)
    return " ".join(out)

def send(text):
    return requests.post(API, json={"text": text}).json()

if __name__ == "__main__":
    text = "This movie was absolutely amazing and inspiring"
    adv = char_attack(text)
    print("Original Text:", text)
    print("Original:", send(text))
    print("\n\n")
    print("Adversarial Text:", adv)
    print("Adversarial:", send(adv))
