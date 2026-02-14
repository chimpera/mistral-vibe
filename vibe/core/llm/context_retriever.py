"""Context window retrieval from OpenAI-compatible servers."""
import httpx
import os
from pydantic import BaseModel

from vibe.core.config import ProviderConfig


class ModelInfo(BaseModel):
    id: str
    max_tokens: int | None = None

    # For LM Studio / llama.cpp format
    status: dict | None = None


class ModelsResponse(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


def extract_ctx_size(model_data: dict) -> int | None:
    """Extract context size from various API response formats."""
    # Standard OpenAI format
    if "max_tokens" in model_data:
        return model_data["max_tokens"]

    # LM Studio / llama.cpp format - check status.args
    status = model_data.get("status", {})
    if isinstance(status, dict):
        args = status.get("args", [])
        if isinstance(args, list):
            for i, arg in enumerate(args):
                if arg == "--ctx-size" and i + 1 < len(args):
                    try:
                        return int(args[i + 1])
                    except (ValueError, TypeError):
                        continue

    return None


class ContextRetriever:
    def __init__(self, provider: ProviderConfig, timeout: float = 10.0) -> None:
        self._provider = provider
        self._timeout = timeout

    async def retrieve_models(self) -> dict[str, int]:
        """GET /models endpoint, return {model_name: max_tokens}."""
        url = f"{self._provider.api_base}/models"
        headers = {"Content-Type": "application/json"}

        if self._provider.api_key_env_var:
            api_key = os.getenv(self._provider.api_key_env_var)
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        async with httpx.AsyncClient(timeout=httpx.Timeout(self._timeout)) as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()

            result: dict[str, int] = {}
            for model in data.get("data", []):
                ctx_size = extract_ctx_size(model)
                if ctx_size:
                    result[model["id"]] = ctx_size

            return result
