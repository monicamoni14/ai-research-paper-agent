import requests


OLLAMA_URL = "http://localhost:11434/api/generate"


def generate_response(prompt):

    payload = {
        "model": "gemma3:4b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    if response.status_code != 200:
       print("Ollama API Error:", response.text)

    response.raise_for_status()

    result = response.json()

    return result["response"]
