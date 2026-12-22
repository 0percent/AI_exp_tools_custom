import random, requests
from nltk.corpus import wordnet as wn
import nltk

nltk.download('wordnet')
nltk.download('omw-1.4')

API = "http://10.10.1.177:5000/analyze"

def synonyms(word):
    s = set()
    for syn in wn.synsets(word):
        for l in syn.lemmas():
            w = l.name().replace("_", " ")
            if w.lower() != word.lower():
                s.add(w)
    return list(s)

def synonym_attack(text, p=0.4):
    out = []
    for w in text.split():
        if w.isalpha() and random.random() < p:
            syns = synonyms(w)
            out.append(random.choice(syns) if syns else w)
        else:
            out.append(w)
    return " ".join(out)

def send(text):
    return requests.post(API, json={"text": text}).json()

if __name__ == "__main__":
    text = "This movie was absolutely amazing and inspiring"
    adv = synonym_attack(text)

    print("Original Text:", text)
    print("Original:", send(text))
    print("\n\n")
    print("Adversarial Text:", adv)
    print("Adversarial:", send(adv))
