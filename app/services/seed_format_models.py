"""Seeding function to populate initial format models from current .env configuration."""

from app import db
from app.models.format_model import FormatModel


def seed_format_models(app):
    """Seed the database with default format models.

    Idempotent: checks for existing alias before creating.
    """
    default_models = [
        {
            "alias": "vLLM Qwen 27B",
            "provider": "openai-compatible",
            "name": "qwen3.6-27b-autoround",
            "base_url": "http://localhost:8000/v1",
            "api_key": None,
            "context_length": None,
            "enabled": True,
        },
        {
            "alias": "LM Studio (default)",
            "provider": "openai-compatible",
            "name": "",
            "base_url": "http://localhost:1234/v1",
            "api_key": None,
            "context_length": None,
            "enabled": True,
        },
        {
            "alias": "Ollama (default)",
            "provider": "openai-compatible",
            "name": "",
            "base_url": "http://localhost:11434/v1",
            "api_key": None,
            "context_length": None,
            "enabled": True,
        },
        {
            "alias": "Llama.cpp (default)",
            "provider": "openai-compatible",
            "name": "",
            "base_url": "http://localhost:12345/v1",
            "api_key": None,
            "context_length": None,
            "enabled": True,
        },
    ]

    created_count = 0
    for model_data in default_models:
        existing = FormatModel.query.filter_by(alias=model_data["alias"]).first()
        if existing:
            continue

        model = FormatModel(
            alias=model_data["alias"],
            provider=model_data["provider"],
            name=model_data["name"],
            base_url=model_data["base_url"],
            api_key=model_data.get("api_key"),
            context_length=model_data.get("context_length"),
            enabled=model_data["enabled"],
        )
        db.session.add(model)
        created_count += 1

    if created_count > 0:
        db.session.commit()

    return created_count
