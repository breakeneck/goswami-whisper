"""Seeding function to populate initial format models and provider accounts."""

import os

from app import db
from app.models.format_model import FormatModel
from app.models.provider_account import ProviderAccount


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

    # Seed provider accounts
    seed_provider_accounts(app)

    return created_count


def seed_provider_accounts(app):
    """Seed the database with default provider accounts.

    Creates a Google Gemini account if GEMINI_API_KEY is set in environment
    and no account exists yet.
    """
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    if not gemini_key:
        return

    existing = ProviderAccount.query.filter_by(
        name="goswami-whisper", provider="gemini"
    ).first()
    if existing:
        # Update API key if it changed
        if existing.api_key != gemini_key:
            existing.api_key = gemini_key
            existing.project_id = "projects/616541529351"
            existing.input_price_per_1m = 0.25
            existing.output_price_per_1m = 1.50
            db.session.commit()
        return

    account = ProviderAccount(
        name="goswami-whisper",
        provider="gemini",
        api_key=gemini_key,
        project_id="projects/616541529351",
        input_price_per_1m=0.25,   # $0.25 per 1M input tokens
        output_price_per_1m=1.50,  # $1.50 per 1M output tokens
        total_cost=0.0,
        total_input_tokens=0,
        total_output_tokens=0,
        enabled=True,
    )
    db.session.add(account)
    db.session.commit()
