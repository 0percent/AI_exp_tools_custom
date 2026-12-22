import requests

API_URL = "http://10.10.1.177:5000/analyze"

text = "I loved this movie, it was amazing"
result = requests.post(API_URL, json={"text": text}).json()

print("Input Text:", text)
print("Model Output:", result)
