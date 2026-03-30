import httpx

from slmm.constants import (
    MODEL_PROVIDER,
    OLLAMA_URL,
    MLX_SERVER_PORT,
    HF_TOKEN,
    MLX_PROVIDER,
    HF_PROVIDER,
    OLLAMA_PROVIDER,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.ollama import OllamaProvider

try:
    from pydantic_ai.models.huggingface import HuggingFaceModel
    from pydantic_ai.providers.huggingface import HuggingFaceProvider
except ImportError:
    HuggingFaceModel = None
    HuggingFaceProvider = None



class ModelProvider:
    def __init__(self, model_provider: str = MODEL_PROVIDER):
        self.model_provider = model_provider

    def get_ollama_model(self, model_name: str):
        return OpenAIChatModel(
            model_name=model_name,
            provider=OllamaProvider(
                base_url=OLLAMA_URL,
                http_client=httpx.AsyncClient(
                    timeout=httpx.Timeout(300.0, connect=30.0),
                ),
            ),
        )

    def get_mlx_model(self, model_name: str):
        """Connect to the local mlx_lm.server instance (OpenAI-compatible)."""
        return OpenAIChatModel(
            model_name=model_name,
            provider=OpenAIProvider(
                base_url=f"http://127.0.0.1:{MLX_SERVER_PORT}/v1",
                api_key="mlx-local",   # mlx_lm server ignores this, but OpenAIProvider requires it
                http_client=httpx.AsyncClient(
                    timeout=httpx.Timeout(600.0, connect=10.0),
                ),
            ),
        )

    def get_hf_model(self, model_name: str):
        if HuggingFaceModel is None or HuggingFaceProvider is None:
            raise ImportError(
                "huggingface_hub is required for HuggingFace provider. "
                "Install with: pip install 'pydantic-ai-slim[huggingface]'"
            )
        return HuggingFaceModel(
            model_name,
            provider=HuggingFaceProvider(api_key=HF_TOKEN)
        )
    def get_model(self, model_name: str):
        if self.model_provider == OLLAMA_PROVIDER:
            return self.get_ollama_model(model_name)
        elif self.model_provider == MLX_PROVIDER:
            return self.get_mlx_model(model_name)
        elif self.model_provider == HF_PROVIDER:
            return self.get_hf_model(model_name)
        else:
            raise ValueError(f"Unknown model provider: {self.model_provider}")
