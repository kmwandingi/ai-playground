import subprocess
from typing import Any, Dict, List, Optional

import httpx


class OllamaClient:
    """Simple OpenAI-compatible client for Ollama."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def list_models(self) -> List[str]:
        url = f"{self.base_url}/models"
        try:
            r = httpx.get(url, timeout=5.0)
            r.raise_for_status()
            data = r.json()
            if "data" in data:
                return [m.get("id") for m in data["data"] if m.get("id")]
        except Exception:
            pass

        try:
            out = subprocess.check_output(["ollama", "list"], text=True)
            names = []
            for line in out.splitlines()[1:]:
                parts = line.split()
                if parts:
                    names.append(parts[0])
            return names
        except Exception:
            return []

    def chat(
        self, 
        model: str, 
        messages: List[Dict[str, str]], 
        params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        payload = {"model": model, "messages": messages}
        if params:
            payload.update({k: v for k, v in params.items() if v is not None})
        with httpx.Client(timeout=60.0) as client:
            r = client.post(url, json=payload)
            r.raise_for_status()
            return r.json()
