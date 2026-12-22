import torch, re, requests
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nltk.corpus import wordnet as wn

API = "http://10.10.1.177:5000/analyze"

MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL)
model.eval()

# ---------------------------
# Send text to target API
# ---------------------------
def send(text):
    return requests.post(API, json={"text": text}).json()

# ---------------------------
# Compute gradient-based word importance
# ---------------------------
def word_importance(text):
    enc = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True
    )

    embeds = model.get_input_embeddings()(enc["input_ids"])
    embeds.requires_grad_(True)
    embeds.retain_grad()

    logits = model(
        inputs_embeds=embeds,
        attention_mask=enc["attention_mask"]
    ).logits

    label = logits.argmax(dim=1)
    loss = torch.nn.functional.cross_entropy(logits, label)
    loss.backward()

    grads = embeds.grad.norm(dim=2)[0].detach().numpy()
    offsets = enc["offset_mapping"][0].tolist()

    words = text.split()
    scores = [0.0] * len(words)

    for g, (s, e) in zip(grads, offsets):
        if s == e:
            continue
        idx = len(text[:s].split()) - 1
        if 0 <= idx < len(words):
            scores[idx] += g

    return words, scores

# ---------------------------
# Gradient-informed synonym attack
# ---------------------------
def gradient_synonym_attack(text):
    words, scores = word_importance(text)
    idx = int(np.argmax(scores))
    target_word = words[idx]

    syns = []
    for syn in wn.synsets(target_word):
        for l in syn.lemmas():
            w = l.name().replace("_", " ")
            if w.lower() != target_word.lower():
                syns.append(w)

    if not syns:
        print("[!] No synonyms found for:", target_word)
        return text

    original_response = send(text)
    best_text = text
    best_conf = original_response["confidence"]
    best_syn = None

    for s in syns[:10]:  # try a few
        candidate = re.sub(rf"\b{target_word}\b", s, text, count=1)
        result = send(candidate)

        if result["confidence"] < best_conf:
            best_conf = result["confidence"]
            best_text = candidate
            best_syn = s

    print(f"[+] Gradient-selected word : '{target_word}'")
    if best_syn:
        print(f"[+] Replaced with synonym : '{best_syn}'")
    else:
        print("[!] No synonym reduced confidence")

    return best_text

# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    text = "The movie was good but not very interesting"

    adv = gradient_synonym_attack(text)

    print("\nOriginal Text:", text)
    print("Original Output:", send(text))

    print("\nAdversarial Text:", adv)
    print("Adversarial Output:", send(adv))
