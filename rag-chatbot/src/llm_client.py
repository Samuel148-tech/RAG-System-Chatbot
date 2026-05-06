"""
llm_client.py — OpenRouter API client (shared by all pipeline modules)
Uses google/gemma-3-27b-it:free or mistralai/mistral-7b-instruct:free
"""
import json
import os
import time
import requests
from typing import Optional
from dotenv import load_dotenv

# Force reload .env every import to pick up updated keys
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"), override=True)
load_dotenv(".env", override=True)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# Working free models (tested)
PRIMARY_MODEL = "openai/gpt-oss-20b:free"
FALLBACK_MODEL = "nvidia/nemotron-nano-9b-v2:free"


def call_llm(
    prompt: str,
    system: str = "",
    max_tokens: int = 512,
    temperature: float = 0.3,
    model: str = PRIMARY_MODEL,
    retries: int = 3,
) -> str:
    """Call OpenRouter LLM API and return text response."""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://rag-chatbot.railway.app",
        "X-Title": "RAG Chatbot",
    }

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    for attempt in range(retries):
        try:
            resp = requests.post(
                OPENROUTER_BASE_URL,
                headers=headers,
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except requests.exceptions.HTTPError as e:
            if resp.status_code == 429:
                wait = 2 ** attempt * 2
                print(f"[LLM] Rate limited, waiting {wait}s...")
                time.sleep(wait)
            elif resp.status_code >= 500:
                print(f"[LLM] Server error {resp.status_code}, retrying...")
                time.sleep(2)
            else:
                print(f"[LLM] HTTP error: {e}")
                break
        except Exception as e:
            print(f"[LLM] Error attempt {attempt+1}: {e}")
            time.sleep(1)

    return ""


def call_llm_json(
    prompt: str,
    system: str = "",
    max_tokens: int = 512,
    model: str = PRIMARY_MODEL,
) -> Optional[dict]:
    """Call LLM and parse JSON from response."""
    response = call_llm(prompt, system=system, max_tokens=max_tokens, model=model)
    if not response:
        return None

    # Extract JSON from response (handle markdown code blocks)
    json_str = response
    if "```json" in json_str:
        json_str = json_str.split("```json")[1].split("```")[0].strip()
    elif "```" in json_str:
        json_str = json_str.split("```")[1].split("```")[0].strip()

    # Find first { or [ in the response
    start = -1
    for i, c in enumerate(json_str):
        if c in "{[":
            start = i
            break
    if start >= 0:
        json_str = json_str[start:]

    # Find matching closing bracket
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        # Try to find valid JSON
        for end in range(len(json_str), 0, -1):
            try:
                return json.loads(json_str[:end])
            except json.JSONDecodeError:
                continue
    return None
