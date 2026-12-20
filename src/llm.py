
import requests


def generate_response(prompt):

    url = "http://localhost:11434/api/generate"

    payload = {
        "model": "qwen2.5:3b",
        "prompt": prompt,
        "stream": False,
        "keep_alive": "10m",

        "options": {
            "temperature": 0.1,
            "num_predict": 400,
            "num_ctx": 2048
        }
    }

    try:

        response = requests.post(
            url,
            json=payload,
            timeout=(30, 600)
        )

        response.raise_for_status()

        return response.json()["response"]

    except requests.exceptions.Timeout:

        return (
            "ERROR: LLM response timed out. "
            "Try reducing the prompt size or using a smaller model."
        )

    except requests.exceptions.RequestException as e:

        return f"LLM ERROR: {str(e)}"
