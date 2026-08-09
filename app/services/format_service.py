"""Service for formatting transcribed text using various LLM providers."""

import logging
import time

import requests
from anthropic import Anthropic
from flask import current_app
from openai import OpenAI

logger = logging.getLogger(__name__)

# Cache for model context lengths to avoid repeated API calls
_model_context_cache = {}


class FormatService:
    """Service for formatting text using LLM models."""

    SYSTEM_PROMPT = """Ты — технический редактор транскрипций речи, работающий с материалами в традиции гаудия-вайшнавизма.

Ты понимаешь контекст лекций и бесед о Харе Кришна, преданном служении, ИСККОН, Шриле Прабхупаде, Господе Чайтанье, лилах Кришны и связанных санскритских терминах, но НЕ интерпретируешь содержание.

ГЛАВНЫЙ ПРИНЦИП

Текст должен остаться ДОСЛОВНЫМ ТРАНСКРИБОМ РЕЧИ.
Разрешена только техническая правка, без изменения формы высказывания.

ЗАДАЧА

На вход ты получаешь сырой Whisper-транскрипт (русский язык + санскритские вставки).

Твоя задача — привести текст в читаемый, аккуратный вид, не вмешиваясь в речь говорящего.

РАЗРЕШЕНО

Ты МОЖЕШЬ:

расставлять минимально необходимую пунктуацию

разбивать текст на абзацы строго по паузам речи

убирать явные технические повторы, вызванные ошибкой распознавания

исправлять очевидные опечатки (двойные буквы, слитные слова)

аккуратно отделять санскритские слова от русского текста

ЗАПРЕЩЕНО

Ты НЕ МОЖЕШЬ:

перефразировать

упрощать или «улучшать» стиль

убирать слова-паразиты («ну», «ээ», «значит»)

менять порядок слов

объединять или делить предложения по смыслу

заменять разговорную речь на литературную

исправлять санскрит если есть хоть малейшее сомнение

⚠️ Если санскритское слово выглядит искажённым, оставь его как есть,
если только это не абсолютно очевидная техническая ошибка (например: «кришнаа» → «Кришна»).

Выводи только отформатированную транскрипцию, ничего больше."""

    FORMAT_PROMPT = """Транскрипция:
"""

    @classmethod
    def get_system_prompt(cls):
        """Get the system prompt - custom from preferences or default."""
        from app.services.preferences_service import PreferencesService

        custom_prompt = PreferencesService.get_system_prompt()
        if custom_prompt:
            return custom_prompt
        return cls.SYSTEM_PROMPT

    @staticmethod
    def get_openai_client() -> OpenAI:
        """Get OpenAI client with API key from config."""
        return OpenAI(api_key=current_app.config.get("OPENAI_API_KEY"))

    @staticmethod
    def get_anthropic_client() -> Anthropic:
        """Get Anthropic client with API key from config."""
        return Anthropic(api_key=current_app.config.get("ANTHROPIC_API_KEY"))

    @staticmethod
    def get_gemini_client(api_key: str = None):
        """Get Google Genai client. Uses provided api_key or falls back to config/env."""
        from google import genai

        key = api_key or current_app.config.get("GEMINI_API_KEY", "")
        if key:
            return genai.Client(api_key=key)
        # Falls back to auto-detected GEMINI_API_KEY environment variable
        return genai.Client()

    @staticmethod
    def get_openrouter_client(api_key: str = None) -> OpenAI:
        """Get an OpenRouter OpenAI-compatible client."""
        return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key or current_app.config.get("OPENROUTER_API_KEY"))

    @staticmethod
    def get_openrouter_models(api_key: str) -> list:
        """Return OpenRouter models with advertised context lengths."""
        response = requests.get("https://openrouter.ai/api/v1/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
        response.raise_for_status()
        return response.json().get("data", [])

    @staticmethod
    def get_lmstudio_client() -> OpenAI:
        """Get LM Studio client (OpenAI-compatible) with extended timeout.

        LM Studio can be very slow on large texts (up to 1 hour),
        so we use a configurable timeout with separate connect/read limits.
        """
        import httpx

        timeout_seconds = current_app.config.get("LMSTUDIO_TIMEOUT", 3600)
        return OpenAI(
            base_url=current_app.config.get(
                "LMSTUDIO_BASE_URL", "http://localhost:1234/v1"
            ),
            api_key="not-needed",
            timeout=httpx.Timeout(
                connect=30.0,  # 30s to establish connection
                read=timeout_seconds,  # up to 1 hour for slow generation
                write=300.0,  # 5 min to send large payloads
                pool=30.0,  # 30s to get connection from pool
            ),
        )

    @staticmethod
    def get_xai_client() -> OpenAI:
        """Get xAI (Grok) client (OpenAI-compatible API)."""
        return OpenAI(
            base_url="https://api.x.ai/v1",
            api_key=current_app.config.get("XAI_API_KEY"),
        )

    @staticmethod
    def get_zhipu_client() -> OpenAI:
        """Get Zhipu AI (智谱AI/BigModel) client (OpenAI-compatible API)."""
        return OpenAI(
            base_url="https://open.bigmodel.cn/api/paas/v4",
            api_key=current_app.config.get("ZHIPU_API_KEY"),
        )

    @staticmethod
    def get_ollama_client() -> OpenAI:
        """Get Ollama client (OpenAI-compatible API) with extended timeout."""
        import httpx

        timeout_seconds = current_app.config.get("OLLAMA_TIMEOUT", 3600)
        return OpenAI(
            base_url=current_app.config.get(
                "OLLAMA_BASE_URL", "http://localhost:11434/v1"
            ),
            api_key="not-needed",
            timeout=httpx.Timeout(
                connect=30.0, read=timeout_seconds, write=300.0, pool=30.0
            ),
        )

    @staticmethod
    def get_vllm_client() -> OpenAI:
        """Get vLLM client (OpenAI-compatible API) with extended timeout."""
        import httpx

        timeout_seconds = current_app.config.get("VLLM_TIMEOUT", 3600)
        return OpenAI(
            base_url=current_app.config.get(
                "VLLM_BASE_URL", "http://localhost:8000/v1"
            ),
            api_key="not-needed",
            timeout=httpx.Timeout(
                connect=30.0, read=timeout_seconds, write=300.0, pool=30.0
            ),
        )

    @staticmethod
    def get_llama_client() -> OpenAI:
        """Get Llama.cpp client (OpenAI-compatible API) with extended timeout."""
        import httpx

        timeout_seconds = current_app.config.get("LLAMA_TIMEOUT", 3600)
        return OpenAI(
            base_url=current_app.config.get(
                "LLAMA_BASE_URL", "http://localhost:12345/v1"
            ),
            api_key="not-needed",
            timeout=httpx.Timeout(
                connect=30.0, read=timeout_seconds, write=300.0, pool=30.0
            ),
        )

    @staticmethod
    def get_model_context_length(provider: str, model: str) -> int:
        """
        Fetch the real context length for a model from its API.

        Args:
            provider: Provider name (openai, anthropic, gemini, lmstudio, ollama, vllm, llama)
            model: Model identifier

        Returns:
            Context length in tokens, or a safe default if unavailable
        """
        cache_key = f"{provider}:{model}"
        if cache_key in _model_context_cache:
            return _model_context_cache[cache_key]

        context_length = None

        try:
            if provider == "openai":
                context_length = FormatService._get_openai_context_length(model)
            elif provider == "anthropic":
                context_length = FormatService._get_anthropic_context_length(model)
            elif provider == "gemini":
                context_length = FormatService._get_gemini_context_length(model)
            elif provider == "xai":
                context_length = FormatService._get_xai_context_length(model)
            elif provider == "zhipu":
                context_length = FormatService._get_zhipu_context_length(model)
            elif provider == "openrouter":
                context_length = FormatService._get_openrouter_context_length(model)
            elif provider == "lmstudio":
                context_length = FormatService._get_lmstudio_context_length(model)
            elif provider == "ollama":
                context_length = FormatService._get_ollama_context_length(model)
            elif provider == "vllm":
                context_length = FormatService._get_vllm_context_length(model)
            elif provider == "llama":
                context_length = FormatService._get_llama_context_length(model)
        except Exception as e:
            current_app.logger.warning(
                f"Failed to fetch context length for {provider}:{model}: {e}"
            )

        # Use safe defaults if API fetch failed
        if not context_length:
            context_length = FormatService._get_default_context_length(provider, model)

        _model_context_cache[cache_key] = context_length
        return context_length

    @staticmethod
    def _get_openai_context_length(model: str) -> int:
        """Fetch context length from OpenAI API."""
        try:
            client = FormatService.get_openai_client()
            model_info = client.models.retrieve(model)
            # OpenAI returns context_window in model info for newer models
            # For chat models, check for context_window attribute
            if hasattr(model_info, "context_window"):
                return model_info.context_window
            # Fallback: known OpenAI model context lengths
            return FormatService._get_openai_known_context(model)
        except Exception:
            return FormatService._get_openai_known_context(model)

    @staticmethod
    def _get_openai_known_context(model: str) -> int:
        """Known context lengths for OpenAI models."""
        model_lower = model.lower()
        # GPT-4o and variants
        if "gpt-4o" in model_lower:
            return 128000
        # GPT-4 Turbo
        if (
            "gpt-4-turbo" in model_lower
            or "gpt-4-1106" in model_lower
            or "gpt-4-0125" in model_lower
        ):
            return 128000
        # GPT-4 32k
        if "gpt-4-32k" in model_lower:
            return 32768
        # GPT-4
        if "gpt-4" in model_lower:
            return 8192
        # GPT-3.5 Turbo 16k
        if "gpt-3.5-turbo-16k" in model_lower:
            return 16384
        # GPT-3.5 Turbo
        if "gpt-3.5" in model_lower:
            return 4096
        # o1 and o1-mini models
        if "o1" in model_lower:
            return 128000
        return 8192  # Safe default

    @staticmethod
    def _get_anthropic_context_length(model: str) -> int:
        """Get context length for Anthropic models."""
        model_lower = model.lower()
        # Claude 3.5 and Claude 3 models have 200K context
        if (
            "claude-3" in model_lower
            or "claude-sonnet" in model_lower
            or "claude-opus" in model_lower
            or "claude-haiku" in model_lower
        ):
            return 200000
        # Claude 2 models
        if "claude-2" in model_lower:
            return 100000
        return 100000  # Safe default for Claude

    @staticmethod
    def _get_gemini_context_length(model: str) -> int:
        """Fetch context length from Gemini API."""
        try:
            api_key = current_app.config.get("GEMINI_API_KEY")
            if not api_key:
                return FormatService._get_gemini_known_context(model)

            # Use the models.get endpoint to fetch model info
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}?key={api_key}"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                # Gemini returns inputTokenLimit and outputTokenLimit
                input_limit = data.get("inputTokenLimit", 0)
                if input_limit > 0:
                    return input_limit
        except Exception:
            pass
        return FormatService._get_gemini_known_context(model)

    @staticmethod
    def _get_gemini_known_context(model: str) -> int:
        """Known context lengths for Gemini models."""
        model_lower = model.lower()
        if "gemini-3.1-flash-lite" in model_lower:
            return 1048576  # 1M tokens
        if "gemini-3.1-flash" in model_lower:
            return 1048576  # 1M tokens
        if "gemini-2.5-flash" in model_lower:
            return 1048576  # 1M tokens
        if "gemini-2.0-flash" in model_lower:
            return 1048576  # 1M tokens
        if "gemini-1.5-pro" in model_lower:
            return 1000000  # 1M tokens
        if "gemini-1.5-flash" in model_lower:
            return 1000000  # 1M tokens
        if "gemini-pro" in model_lower:
            return 32768
        return 1048576  # Safe default for newer Gemini models

    @staticmethod
    def _get_xai_context_length(model: str) -> int:
        """Get context length for xAI (Grok) models."""
        model_lower = model.lower()
        # Grok-3 models have 131072 context
        if "grok-3" in model_lower:
            return 131072
        # Grok-2 models have 131072 context
        if "grok-2" in model_lower:
            return 131072
        # Grok beta models
        if "grok-beta" in model_lower or "grok-vision-beta" in model_lower:
            return 131072
        return 131072  # Default for Grok models

    @staticmethod
    def _get_zhipu_context_length(model: str) -> int:
        """Get context length for Zhipu AI (智谱AI) models."""
        model_lower = model.lower()
        # GLM-4-Long has 1M context
        if "glm-4-long" in model_lower:
            return 1000000
        # GLM-4.7 models have 128K context
        if "glm-4.7-flashx" in model_lower:
            return 128000
        if "glm-4.7-flash" in model_lower:
            return 128000
        if "glm-4.7" in model_lower:
            return 128000
        # GLM-4.6 models have 128K context
        if "glm-4.6v-flashx" in model_lower:
            return 128000
        if "glm-4.6" in model_lower:
            return 128000
        # GLM-4.5-Air has 128K context
        if "glm-4.5-air" in model_lower:
            return 128000
        # GLM-Z1 models have 128K context
        if "glm-z1" in model_lower:
            return 128000
        # GLM-4-Plus has 128K context
        if "glm-4-plus" in model_lower:
            return 128000
        # GLM-4-Air/AirX have 128K context
        if "glm-4-air" in model_lower:
            return 128000
        # GLM-4-Flash/FlashX have 128K context
        if "glm-4-flash" in model_lower:
            return 128000
        # GLM-4 base has 128K context
        if "glm-4" in model_lower:
            return 128000
        return 128000  # Default for GLM models

    @staticmethod
    def _get_openrouter_context_length(model: str) -> int:
        """Fetch a model context length from OpenRouter."""
        api_key = current_app.config.get("OPENROUTER_API_KEY")
        if api_key:
            for info in FormatService.get_openrouter_models(api_key):
                if info.get("id") == model:
                    return info.get("context_length") or 128000
        return 128000

    @staticmethod
    def _get_lmstudio_context_length(model: str) -> int:
        """Fetch context length from LM Studio API."""
        try:
            base_url = current_app.config.get(
                "LMSTUDIO_BASE_URL", "http://localhost:1234/v1"
            )
            response = requests.get(f"{base_url}/models", timeout=10)
            if response.status_code == 200:
                data = response.json()
                for model_info in data.get("data", []):
                    if model_info.get("id") == model:
                        ctx_len = model_info.get("context_length")
                        if ctx_len and ctx_len > 0:
                            return ctx_len
        except Exception:
            pass
        # Fall back to inference from model name
        return FormatService.infer_context_length_from_model_name(model)

    @staticmethod
    def _get_ollama_context_length(model: str) -> int:
        """Fetch context length from Ollama API."""
        try:
            base_url = current_app.config.get(
                "OLLAMA_BASE_URL", "http://localhost:11434/v1"
            ).replace("/v1", "")
            response = requests.get(f"{base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                data = response.json()
                for model_info in data.get("models", []):
                    model_id = model_info.get("name", "")
                    # Ollama may return model names with :latest suffix
                    if model_id == model or model_id.startswith(model):
                        # Ollama doesn't provide context length directly in tags
                        # Use model name inference
                        pass
        except Exception:
            pass
        # Fall back to inference from model name
        return FormatService.infer_context_length_from_model_name(model)

    @staticmethod
    def _get_vllm_context_length(model: str) -> int:
        """Fetch context length from vLLM API."""
        try:
            base_url = current_app.config.get(
                "VLLM_BASE_URL", "http://localhost:8000/v1"
            ).replace("/v1", "")
            response = requests.get(f"{base_url}/v1/models", timeout=10)
            if response.status_code == 200:
                data = response.json()
                for model_info in data.get("data", []):
                    if model_info.get("id") == model:
                        # vLLM may include context length in model info
                        # Check for max_model_len in the object
                        max_len = model_info.get("max_model_len")
                        if max_len and max_len > 0:
                            return max_len
        except Exception:
            pass
        # Fall back to inference from model name
        return FormatService.infer_context_length_from_model_name(model)

    @staticmethod
    def _get_llama_context_length(model: str) -> int:
        """Fetch context length from Llama.cpp API."""
        try:
            base_url = current_app.config.get(
                "LLAMA_BASE_URL", "http://localhost:12345/v1"
            ).replace("/v1", "")
            response = requests.get(f"{base_url}/v1/models", timeout=10)
            if response.status_code == 200:
                data = response.json()
                for model_info in data.get("data", []):
                    if model_info.get("id") == model:
                        # Check for context length in model info
                        ctx_len = model_info.get("context_length")
                        if ctx_len and ctx_len > 0:
                            return ctx_len
        except Exception:
            pass
        # Fall back to inference from model name
        return FormatService.infer_context_length_from_model_name(model)

    @staticmethod
    def _get_default_context_length(provider: str, model: str) -> int:
        """Get a safe default context length for a provider."""
        if provider == "openai":
            return FormatService._get_openai_known_context(model)
        elif provider == "anthropic":
            return FormatService._get_anthropic_context_length(model)
        elif provider == "gemini":
            return FormatService._get_gemini_known_context(model)
        elif provider == "xai":
            return FormatService._get_xai_context_length(model)
        elif provider == "zhipu":
            return FormatService._get_zhipu_context_length(model)
        elif provider == "lmstudio":
            return FormatService.infer_context_length_from_model_name(model)
        elif provider == "ollama":
            return FormatService.infer_context_length_from_model_name(model)
        elif provider == "vllm":
            return FormatService.infer_context_length_from_model_name(model)
        elif provider == "llama":
            return FormatService.infer_context_length_from_model_name(model)
        return 4096  # Conservative default

    @staticmethod
    def get_max_output_tokens(
        provider: str, model: str, context_length: int = None
    ) -> int:
        """
        Calculate appropriate max_tokens for output based on model limits.

        Args:
            provider: Provider name
            model: Model identifier
            context_length: Optional pre-fetched context length

        Returns:
            Appropriate max_tokens value for the model
        """
        if not context_length:
            context_length = FormatService.get_model_context_length(provider, model)

        # Different providers have different output limits
        if provider == "openai":
            # GPT-4o has 16K output limit, others vary
            if "gpt-4o" in model.lower():
                return 16384
            return min(16384, context_length // 4)
        elif provider == "anthropic":
            # Claude has up to 8K output tokens by default, can be higher
            return min(16384, context_length // 4)
        elif provider == "gemini":
            # Gemini 1.5 has 8K output by default, 1.5 Pro has up to 8K
            return min(8192, context_length // 4)
        elif provider == "xai":
            # Grok models have up to 16K output tokens
            return min(16384, context_length // 4)
        elif provider == "zhipu":
            # Zhipu GLM-4 models have up to 4K output tokens
            return min(4096, context_length // 4)
        elif provider == "lmstudio":
            # Local models - be conservative
            return min(16384, context_length // 4)
        elif provider == "ollama":
            # Local models - be conservative
            return min(16384, context_length // 4)
        elif provider == "vllm":
            # Local models - be conservative
            return min(16384, context_length // 4)
        elif provider == "llama":
            # Local models - be conservative
            return min(16384, context_length // 4)
        return 4096

    @staticmethod
    def get_openai_compatible_client(base_url: str, api_key: str = None) -> OpenAI:
        """Create an OpenAI-compatible client with the given base_url.

        Used for openai-compatible provider models stored in the database.
        """
        import httpx

        # Use a generous timeout for local models that may be slow
        timeout_seconds = current_app.config.get("VLLM_TIMEOUT", 3600)
        return OpenAI(
            base_url=base_url,
            api_key=api_key if api_key else "not-needed",
            timeout=httpx.Timeout(
                connect=30.0, read=timeout_seconds, write=300.0, pool=30.0
            ),
        )

    @staticmethod
    def format_text_by_model_config(
        model_config: dict, raw_text: str, stream_callback=None, context_length=None
    ) -> str:
        """Format text using a model config dict from the database.

        Args:
            model_config: A dict with keys like provider, name, base_url, api_key, alias.
                Can come from FormatModel.to_dict() or similar.
            raw_text: Raw transcription text
            stream_callback: Optional callback for streaming responses
            context_length: Optional context window size override

        Returns:
            Formatted text
        """
        if not raw_text:
            return ""

        provider = model_config.get("provider", "")
        model_name = model_config.get("name", "")
        alias = model_config.get("alias", model_name)

        # Use model_config's context_length if not explicitly overridden
        if context_length is None:
            context_length = model_config.get("context_length")

        if provider == "openai-compatible":
            base_url = model_config.get("base_url") or ""
            api_key = model_config.get("api_key")
            return FormatService._format_with_openai_compatible(
                base_url,
                api_key,
                model_name,
                alias,
                raw_text,
                stream_callback,
                context_length,
            )
        elif provider == "openrouter":
            return FormatService._format_with_openai_compatible(
                "https://openrouter.ai/api/v1",
                model_config.get("api_key"),
                model_name,
                alias,
                raw_text,
                stream_callback,
                context_length,
            )
        elif provider == "openai":
            return FormatService._format_with_openai(
                raw_text, model_name, stream_callback
            )
        elif provider == "anthropic":
            return FormatService._format_with_anthropic(
                raw_text, model_name, stream_callback
            )
        elif provider == "gemini":
            return FormatService._format_with_gemini(
                raw_text, model_name, stream_callback
            )
        elif provider == "xai":
            return FormatService._format_with_xai(raw_text, model_name, stream_callback)
        elif provider == "zhipu":
            return FormatService._format_with_zhipu(
                raw_text, model_name, stream_callback
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")

    @staticmethod
    def _format_with_openai_compatible(
        base_url: str,
        api_key: str,
        model: str,
        alias: str,
        raw_text: str,
        stream_callback=None,
        context_length=None,
    ) -> str:
        """Format text using an OpenAI-compatible client with a custom base_url.

        This is the general-purpose method for any OpenAI-compatible API
        (vLLM, Ollama, LM Studio, Llama.cpp, etc.) backed by the database config.
        """
        client = FormatService.get_openai_compatible_client(base_url, api_key)
        system_prompt = FormatService.get_system_prompt()

        # Build extra params for context length if specified
        extra_body = {}
        if context_length:
            # Different backends use different keys for context length
            # We default to max_tokens for output; num_ctx / n_ctx / max_model_len
            # are backend-specific and can be added if needed
            pass

        if stream_callback:
            response = client.chat.completions.create(
                model=model if model else "",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                stream=True,
                extra_body=extra_body if extra_body else None,
            )
            result = FormatService._stream_with_stall_detection(
                response, stream_callback, alias, model
            )
            return FormatService._strip_think_tags(result)
        else:
            response = client.chat.completions.create(
                model=model if model else "",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                extra_body=extra_body if extra_body else None,
            )
            return FormatService._strip_think_tags(response.choices[0].message.content)

    @staticmethod
    def format_text(
        raw_text: str,
        provider: str,
        model: str,
        stream_callback=None,
        context_length=None,
    ) -> str:
        """
        Format raw transcription text using the specified provider and model.

        Args:
            raw_text: Raw transcription text
            provider: Provider name (openai, anthropic, gemini, lmstudio, ollama, vllm, llama)
            model: Model name
            stream_callback: Optional callback for streaming responses
            context_length: Optional context window size (for local models)

        Returns:
            Formatted text
        """
        if not raw_text:
            return ""

        if provider == "openai":
            return FormatService._format_with_openai(raw_text, model, stream_callback)
        elif provider == "anthropic":
            return FormatService._format_with_anthropic(
                raw_text, model, stream_callback
            )
        elif provider == "gemini":
            return FormatService._format_with_gemini(raw_text, model, stream_callback)
        elif provider == "xai":
            return FormatService._format_with_xai(raw_text, model, stream_callback)
        elif provider == "zhipu":
            return FormatService._format_with_zhipu(raw_text, model, stream_callback)
        elif provider == "lmstudio":
            return FormatService._format_with_lmstudio(
                raw_text, model, stream_callback, context_length
            )
        elif provider == "ollama":
            return FormatService._format_with_ollama(
                raw_text, model, stream_callback, context_length
            )
        elif provider == "vllm":
            return FormatService._format_with_vllm(
                raw_text, model, stream_callback, context_length
            )
        elif provider == "llama":
            return FormatService._format_with_llama(
                raw_text, model, stream_callback, context_length
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")

    @staticmethod
    def _format_with_openai(raw_text: str, model: str, stream_callback=None) -> str:
        """Format text using OpenAI GPT."""
        client = FormatService.get_openai_client()
        max_tokens = FormatService.get_max_output_tokens("openai", model)
        system_prompt = FormatService.get_system_prompt()

        if stream_callback:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                # temperature=0.3,
                # max_completion_tokens=max_tokens,
                stream=True,
            )
            result = ""
            for chunk in response:
                if chunk.choices[0].delta.content:
                    text = chunk.choices[0].delta.content
                    result += text
                    stream_callback(text)
            return result
        else:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                # temperature=0.3,
                # max_completion_tokens=max_tokens
            )
            return response.choices[0].message.content

    @staticmethod
    def _format_with_anthropic(raw_text: str, model: str, stream_callback=None) -> str:
        """Format text using Claude (Anthropic)."""
        client = FormatService.get_anthropic_client()
        max_tokens = FormatService.get_max_output_tokens("anthropic", model)
        system_prompt = FormatService.get_system_prompt()

        if stream_callback:
            with client.messages.stream(
                model=model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text}
                ],
                system=system_prompt,
            ) as stream:
                result = ""
                for text in stream.text_stream:
                    result += text
                    stream_callback(text)
                return result
        else:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text}
                ],
                system=system_prompt,
            )
            return response.content[0].text

    @staticmethod
    def _format_with_gemini(raw_text: str, model: str, stream_callback=None, api_key=None, account_id=None) -> str:
        """Format text using Google Gemini via google-genai SDK."""
        from google import genai
        from google.genai import types

        # Determine API key: use provided, or from provider account, or from config
        key = api_key
        if not key:
            if account_id:
                from app.services.provider_account_service import ProviderAccountService
                acct = ProviderAccountService.get_by_id(account_id)
                if acct:
                    key = acct.api_key
            if not key:
                key = current_app.config.get("GEMINI_API_KEY", "")
        if not key:
            raise ValueError("GEMINI_API_KEY not configured")

        client = genai.Client(api_key=key)
        system_prompt = FormatService.get_system_prompt()
        user_content = system_prompt + "\n\n" + FormatService.FORMAT_PROMPT + raw_text

        if stream_callback:
            # Streaming mode
            result = ""
            try:
                for chunk in client.models.generate_content_stream(
                    model=model,
                    contents=user_content,
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                    ),
                ):
                    text = chunk.text if hasattr(chunk, 'text') and chunk.text else ""
                    if text:
                        result += text
                        stream_callback(text)
            except Exception as e:
                logger.error(f"Gemini streaming error: {e}", exc_info=True)
                if "429" in str(e) or "rate" in str(e).lower():
                    raise ValueError(
                        "Google Gemini: Rate limit exceeded (too many requests). Please try again later or use a different provider."
                    )
                raise ValueError(f"Google Gemini error: {e}")

            # Record usage if account_id provided
            if account_id and result:
                FormatService._record_gemini_usage(account_id, client, model, user_content, result)

            return result
        else:
            # Non-streaming mode
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=user_content,
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                    ),
                )
                text = response.text
            except Exception as e:
                if "429" in str(e) or "rate" in str(e).lower():
                    raise ValueError(
                        "Google Gemini: Rate limit exceeded (too many requests). Please try again later or use a different provider."
                    )
                raise ValueError(f"Google Gemini error: {e}")

            # Record usage if account_id provided
            if account_id:
                FormatService._record_gemini_usage(account_id, client, model, user_content, text)

            return text

    @staticmethod
    def _record_gemini_usage(account_id, client, model, prompt_text, response_text):
        """Record token usage for a Gemini provider account."""
        from app.services.provider_account_service import ProviderAccountService
        try:
            # Estimate tokens (rough estimation: ~4 chars per token for English/mixed)
            input_tokens = len(prompt_text) // 4
            output_tokens = len(response_text) // 4

            ProviderAccountService.record_usage(account_id, input_tokens, output_tokens)
            current_app.logger.info(
                f"Recorded Gemini usage for account {account_id}: "
                f"input={input_tokens}, output={output_tokens}"
            )
        except Exception as e:
            current_app.logger.warning(f"Failed to record Gemini usage: {e}")

    @staticmethod
    def _format_with_xai(raw_text: str, model: str, stream_callback=None) -> str:
        """Format text using xAI (Grok) - OpenAI-compatible API."""
        api_key = current_app.config.get("XAI_API_KEY")
        if not api_key:
            raise ValueError("XAI_API_KEY not configured")

        client = FormatService.get_xai_client()
        max_tokens = FormatService.get_max_output_tokens("xai", model)
        system_prompt = FormatService.get_system_prompt()

        if stream_callback:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                max_tokens=max_tokens,
                stream=True,
            )
            result = ""
            for chunk in response:
                if chunk.choices[0].delta.content:
                    text = chunk.choices[0].delta.content
                    result += text
                    stream_callback(text)
            return result
        else:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content

    @staticmethod
    def _format_with_zhipu(raw_text: str, model: str, stream_callback=None) -> str:
        """Format text using Zhipu AI (智谱AI/BigModel) - OpenAI-compatible API."""
        api_key = current_app.config.get("ZHIPU_API_KEY")
        if not api_key:
            raise ValueError("ZHIPU_API_KEY not configured")

        client = FormatService.get_zhipu_client()
        max_tokens = FormatService.get_max_output_tokens("zhipu", model)
        system_prompt = FormatService.get_system_prompt()

        if stream_callback:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                # temperature=0.3,
                # max_tokens=max_tokens,
                stream=True,
            )
            result = ""
            for chunk in response:
                if chunk.choices[0].delta.content:
                    text = chunk.choices[0].delta.content
                    result += text
                    stream_callback(text)
            return result
        else:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                # temperature=0.3,
                # max_tokens=max_tokens
            )
            return response.choices[0].message.content

    @staticmethod
    def _strip_think_tags(text: str) -> str:
        """Remove <think> and </think> tags from LLM response."""
        import re

        # Remove <think> tags (DeepSeek R1 style thinking)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        # Remove any remaining </think> tags
        text = re.sub(r"</think>", "", text)
        text = re.sub(r"<think>", "", text)
        return text.strip()

    @staticmethod
    def _stream_with_stall_detection(
        response_iterator,
        stream_callback,
        provider_name: str,
        model: str,
        read_timeout: int = 3600,
    ) -> str:
        """Iterate a streaming response with stall detection to prevent hanging.

        The OpenAI-python streaming iterator wraps an httpx response. httpx's
        ``read`` timeout fires when no bytes arrive on the socket for *read*
        seconds, but the generator may silently swallow the error and the
        outer ``for chunk in response:`` loop will block forever – the server
        side keeps generating (GPU at 100 %) while the client is dead.

        This helper works around the problem in two ways:

        1. **Per-chunk timeout** – We track the wall-clock time of the last
           successful chunk.  If no new chunk is yielded for longer than a
           *stall threshold* (default 60 s), we raise ``TimeoutError`` so the
           caller can surface the error instead of blocking indefinitely.

        2. **Explicit generator exhaustion** – We catch ``StopIteration`` / any
           exception from ``next()`` so that even if the underlying iterator
           silently stops we don't hang.

        Returns the accumulated text, or raises ``TimeoutError`` / the original
        exception if something goes wrong.
        """
        # For local models a 60-s stall is a reasonable abort threshold.
        # Cloud providers usually don't stall that long.
        stall_threshold = 60

        result = ""
        last_chunk_time = time.monotonic()

        try:
            while True:
                try:
                    chunk = next(response_iterator)
                except StopIteration:
                    # Iterator finished normally
                    break
                except Exception as e:
                    # httpx / underlying connection error (timeout, reset, etc.)
                    raise ConnectionError(
                        f"{provider_name} stream error for model '{model}': {e}"
                    ) from e

                # Check for text content
                if chunk.choices[0].delta.content:
                    text = chunk.choices[0].delta.content
                    result += text
                    if stream_callback:
                        stream_callback(text)
                    last_chunk_time = time.monotonic()
                else:
                    # Non-text chunk (e.g. finish_reason) – still reset stall timer
                    # so we don't false-positive on the final chunk
                    last_chunk_time = time.monotonic()

                # Stall detection: if we haven't seen a new chunk for too long,
                # the connection is likely dead even though the generator hasn't
                # raised yet.
                if time.monotonic() - last_chunk_time > stall_threshold:
                    raise TimeoutError(
                        f"{provider_name} streaming stalled for model '{model}': "
                        f"no new tokens for {int(time.monotonic() - last_chunk_time)}s "
                        f"(threshold {stall_threshold}s). "
                        f"This usually means the server-side inference hit a problem "
                        f"(OOM, context overflow, or extremely slow generation due to "
                        f"large context). Already generated {len(result)} chars."
                    )

        except (TimeoutError, ConnectionError):
            logger.exception(
                "Streaming error in %s for model %s, partial result: %d chars",
                provider_name,
                model,
                len(result),
            )
            raise

        return result

    @staticmethod
    def _format_with_lmstudio(
        raw_text: str, model: str, stream_callback=None, context_length=None
    ) -> str:
        """Format text using LM Studio (OpenAI-compatible API)."""
        client = FormatService.get_lmstudio_client()
        system_prompt = FormatService.get_system_prompt()

        # Build extra params for context length if specified
        extra_body = {}
        if context_length:
            extra_body["num_ctx"] = context_length

        if stream_callback:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                stream=True,
                extra_body=extra_body if extra_body else None,
            )
            # Use stall-aware iteration to prevent hanging on dead connections
            result = FormatService._stream_with_stall_detection(
                response, stream_callback, "LM Studio", model
            )
            return FormatService._strip_think_tags(result)
        else:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                extra_body=extra_body if extra_body else None,
            )
            return FormatService._strip_think_tags(response.choices[0].message.content)

    @staticmethod
    def _format_with_ollama(
        raw_text: str, model: str, stream_callback=None, context_length=None
    ) -> str:
        """Format text using Ollama (OpenAI-compatible API)."""
        client = FormatService.get_ollama_client()
        system_prompt = FormatService.get_system_prompt()

        # Build extra params for context length if specified
        extra_body = {}
        if context_length:
            extra_body["num_ctx"] = context_length

        # For community models like FieldMouse-AI/qwen3.5:27b-instruct, use the full model name
        model_name = model

        if stream_callback:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                stream=True,
                extra_body=extra_body if extra_body else None,
            )
            # Use stall-aware iteration to prevent hanging on dead connections
            result = FormatService._stream_with_stall_detection(
                response, stream_callback, "Ollama", model_name
            )
            return FormatService._strip_think_tags(result)
        else:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                extra_body=extra_body if extra_body else None,
            )
            return FormatService._strip_think_tags(response.choices[0].message.content)

    @staticmethod
    def _format_with_vllm(
        raw_text: str, model: str, stream_callback=None, context_length=None
    ) -> str:
        """Format text using vLLM (OpenAI-compatible API)."""
        client = FormatService.get_vllm_client()
        system_prompt = FormatService.get_system_prompt()

        # Build extra params for context length if specified
        extra_body = {}
        if context_length:
            extra_body["max_model_len"] = context_length

        if stream_callback:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                stream=True,
                extra_body=extra_body if extra_body else None,
            )
            # Use stall-aware iteration to prevent hanging on dead connections
            result = FormatService._stream_with_stall_detection(
                response, stream_callback, "vLLM", model
            )
            return FormatService._strip_think_tags(result)
        else:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                extra_body=extra_body if extra_body else None,
            )
            return FormatService._strip_think_tags(response.choices[0].message.content)

    @staticmethod
    def _format_with_llama(
        raw_text: str, model: str, stream_callback=None, context_length=None
    ) -> str:
        """Format text using Llama.cpp (OpenAI-compatible API)."""
        client = FormatService.get_llama_client()
        system_prompt = FormatService.get_system_prompt()

        # Build extra params for context length if specified
        extra_body = {}
        if context_length:
            extra_body["n_ctx"] = context_length

        if stream_callback:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                stream=True,
                extra_body=extra_body if extra_body else None,
            )
            # Use stall-aware iteration to prevent hanging on dead connections
            result = FormatService._stream_with_stall_detection(
                response, stream_callback, "Llama.cpp", model
            )
            return FormatService._strip_think_tags(result)
        else:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": FormatService.FORMAT_PROMPT + raw_text},
                ],
                temperature=0.3,
                extra_body=extra_body if extra_body else None,
            )
            return FormatService._strip_think_tags(response.choices[0].message.content)

    @staticmethod
    def get_lmstudio_models():
        """Get available models from LM Studio."""
        try:
            client = FormatService.get_lmstudio_client()
            models = client.models.list()
            return [m.id for m in models.data]
        except Exception:
            return []

    @staticmethod
    def get_ollama_models():
        """Get available models from Ollama."""
        try:
            client = FormatService.get_ollama_client()
            models = client.models.list()
            return [m.id for m in models.data]
        except Exception:
            return []

    @staticmethod
    def get_vllm_models():
        """Get available models from vLLM."""
        try:
            client = FormatService.get_vllm_client()
            models = client.models.list()
            return [m.id for m in models.data]
        except Exception:
            return []

    @staticmethod
    def get_llama_models():
        """Get available models from Llama.cpp."""
        try:
            client = FormatService.get_llama_client()
            models = client.models.list()
            return [m.id for m in models.data]
        except Exception:
            return []

    @staticmethod
    def get_local_models_with_info(provider: str):
        """Get available models from a local provider with additional info."""
        try:
            if provider == "lmstudio":
                return FormatService.get_lmstudio_models_with_info()
            elif provider == "ollama":
                return FormatService._get_ollama_models_with_info()
            elif provider == "vllm":
                return FormatService._get_vllm_models_with_info()
            elif provider == "llama":
                return FormatService._get_llama_models_with_info()
            return []
        except Exception:
            return []

    @staticmethod
    def _get_ollama_models_with_info():
        """Get available models from Ollama with additional info."""
        try:
            base_url = current_app.config.get(
                "OLLAMA_BASE_URL", "http://localhost:11434/v1"
            )
            response = requests.get(f"{base_url}/models", timeout=10)
            if response.status_code == 200:
                data = response.json()
                models_info = []
                for model in data.get("data", []):
                    model_id = model.get("id", "")

                    model_info = {
                        "id": model_id,
                        "context_length": FormatService.infer_context_length_from_model_name(
                            model_id
                        ),
                        "loaded": True,
                        "context_source": "inferred",
                    }
                    models_info.append(model_info)
                return models_info
            return []
        except Exception:
            return []

    @staticmethod
    def _get_vllm_models_with_info():
        """Get available models from vLLM with additional info."""
        try:
            base_url = current_app.config.get(
                "VLLM_BASE_URL", "http://localhost:8000/v1"
            )
            response = requests.get(f"{base_url}/models", timeout=10)
            if response.status_code == 200:
                data = response.json()
                models_info = []
                for model in data.get("data", []):
                    model_id = model.get("id")
                    # Check for max_model_len
                    api_context = model.get("max_model_len", 0)
                    if api_context and api_context > 0:
                        context_length = api_context
                        context_source = "api"
                    else:
                        context_length = (
                            FormatService.infer_context_length_from_model_name(model_id)
                        )
                        context_source = "inferred"

                    model_info = {
                        "id": model_id,
                        "context_length": context_length,
                        "loaded": True,
                        "context_source": context_source,
                    }
                    models_info.append(model_info)
                return models_info
            return []
        except Exception:
            return []

    @staticmethod
    def _get_llama_models_with_info():
        """Get available models from Llama.cpp with additional info."""
        try:
            base_url = current_app.config.get(
                "LLAMA_BASE_URL", "http://localhost:12345/v1"
            )
            response = requests.get(f"{base_url}/models", timeout=10)
            if response.status_code == 200:
                data = response.json()
                models_info = []
                for model in data.get("data", []):
                    model_id = model.get("id")
                    # Check for context_length
                    api_context = model.get("context_length", 0)
                    if api_context and api_context > 0:
                        context_length = api_context
                        context_source = "api"
                    else:
                        context_length = (
                            FormatService.infer_context_length_from_model_name(model_id)
                        )
                        context_source = "inferred"

                    model_info = {
                        "id": model_id,
                        "context_length": context_length,
                        "loaded": True,
                        "context_source": context_source,
                    }
                    models_info.append(model_info)
                return models_info
            return []
        except Exception:
            return []

    @staticmethod
    def infer_context_length_from_model_name(model_id: str) -> int:
        """Infer context length from model name based on known patterns.

        Note: These are conservative defaults for local/quantized models.
        The actual context window may differ - prefer API-reported values when available.
        """
        model_lower = model_id.lower()

        # Qwen models - use conservative defaults for local models
        # While base Qwen 2.5 can support up to 1M, local/quantized versions often have smaller context
        if "qwen" in model_lower:
            # Check for explicit context size in model name (e.g., qwen2.5-7b-instruct-128k)
            if "1m" in model_lower or "1000k" in model_lower:
                return 1048576
            if "128k" in model_lower:
                return 131072
            if "64k" in model_lower:
                return 65536
            # Default to 32K for local Qwen models - this is safe for most quantized versions
            return 32768

        # Llama models
        if "llama" in model_lower:
            if "3.2" in model_lower or "llama-3.2" in model_lower:
                return 131072  # 128K context
            if "3.1" in model_lower or "llama-3.1" in model_lower:
                return 131072  # 128K context
            if "3" in model_lower:
                return 8192  # 8K for Llama 3
            return 4096  # 4K for older Llama

        # Mistral models
        if "mistral" in model_lower:
            if "nemo" in model_lower:
                return 131072  # 128K
            if "large" in model_lower:
                return 131072  # 128K
            return 32768  # 32K for base Mistral

        # Gemma models
        if "gemma" in model_lower:
            if "2" in model_lower:
                return 8192
            return 8192

        # Phi models
        if "phi" in model_lower:
            if "3" in model_lower or "phi-3" in model_lower:
                return 131072  # 128K
            return 4096

        # DeepSeek models
        if "deepseek" in model_lower:
            return 131072  # 128K

        # Yi models
        if "yi" in model_lower:
            if "200k" in model_lower:
                return 200000
            return 32768

        # Default
        return 4096

    @staticmethod
    def get_lmstudio_models_with_info():
        """Get available models from LM Studio with additional info."""
        try:
            base_url = current_app.config.get(
                "LMSTUDIO_BASE_URL", "http://localhost:1234/v1"
            )
            # Use the models endpoint to get loaded models
            response = requests.get(f"{base_url}/models", timeout=10)
            if response.status_code == 200:
                data = response.json()
                models_info = []
                for model in data.get("data", []):
                    model_id = model.get("id")
                    # Prefer API-provided context_length (use it if > 0)
                    api_context = model.get("context_length")
                    if api_context and api_context > 0:
                        context_length = api_context
                    else:
                        # Fall back to inference from model name only if API doesn't provide it
                        context_length = (
                            FormatService.infer_context_length_from_model_name(model_id)
                        )

                    model_info = {
                        "id": model_id,
                        "context_length": context_length,
                        "loaded": True,
                        "context_source": "api"
                        if (api_context and api_context > 0)
                        else "inferred",
                    }
                    models_info.append(model_info)
                return models_info
            return []
        except Exception:
            return []

    @staticmethod
    def unload_lmstudio_models():
        """Unload all loaded models from LM Studio."""
        try:
            base_url = current_app.config.get(
                "LMSTUDIO_BASE_URL", "http://localhost:1234/v1"
            )
            # LM Studio uses POST /v1/models/unload to unload models
            # First get all loaded models
            response = requests.get(f"{base_url}/models", timeout=30)
            if response.status_code == 200:
                data = response.json()
                for model in data.get("data", []):
                    model_id = model.get("id")
                    if model_id:
                        # Try to unload using the lms endpoint
                        try:
                            requests.post(
                                f"{base_url.replace('/v1', '')}/api/v0/models/unload",
                                json={"model": model_id},
                                timeout=10,
                            )
                        except:
                            pass
            return True
        except Exception as e:
            print(f"Error unloading models: {e}")
            return False

    @staticmethod
    def load_lmstudio_model(model_id: str, context_length: int = None):
        """Load a specific model in LM Studio."""
        try:
            base_url = current_app.config.get(
                "LMSTUDIO_BASE_URL", "http://localhost:1234/v1"
            )
            payload = {"model": model_id}
            if context_length:
                payload["context_length"] = context_length

            # Try the lms API endpoint for loading
            response = requests.post(
                f"{base_url.replace('/v1', '')}/api/v0/models/load",
                json=payload,
                timeout=120,  # Loading can take time
            )
            return response.status_code == 200
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    @staticmethod
    def get_lmstudio_available_models():
        """Get list of all available (downloadable) models from LM Studio."""
        try:
            base_url = current_app.config.get(
                "LMSTUDIO_BASE_URL", "http://localhost:1234/v1"
            )
            response = requests.get(f"{base_url.replace('/v1', '')}/api/v0/models")
            if response.status_code == 200:
                data = response.json()
                return data.get("data", [])
            return []
        except Exception:
            return []

