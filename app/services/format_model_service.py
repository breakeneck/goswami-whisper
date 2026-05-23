"""Service for managing format LLM models in the database."""

from datetime import datetime
from typing import Optional

from app import db
from app.models.format_model import FormatModel


class FormatModelService:
    """CRUD service for FormatModel records."""

    @classmethod
    def get_enabled(cls) -> dict:
        """Return all enabled format models as dicts, grouped by provider type."""
        models = FormatModel.query.filter_by(enabled=True).all()
        grouped = {}
        for model in models:
            provider = model.provider
            if provider not in grouped:
                grouped[provider] = []
            grouped[provider].append(model.to_dict())
        return grouped

    @classmethod
    def get_by_id(cls, model_id: int) -> Optional[FormatModel]:
        """Return a single FormatModel by id, or None."""
        return FormatModel.query.get(model_id)

    @classmethod
    def create_or_update(cls, data: dict) -> FormatModel:
        """Create a new model or update if alias already exists.

        data has keys: alias, provider, name, base_url, api_key, context_length
        """
        existing = FormatModel.query.filter_by(alias=data["alias"]).first()
        if existing:
            existing.provider = data.get("provider", existing.provider)
            existing.name = data.get("name", existing.name)
            existing.base_url = data.get("base_url", existing.base_url)
            if "api_key" in data:
                existing.api_key = data["api_key"]
            existing.context_length = data.get(
                "context_length", existing.context_length
            )
            existing.updated_at = datetime.utcnow()
            db.session.commit()
            return existing

        model = FormatModel(
            alias=data["alias"],
            provider=data["provider"],
            name=data["name"],
            base_url=data.get("base_url"),
            api_key=data.get("api_key"),
            context_length=data.get("context_length"),
            enabled=data.get("enabled", True),
        )
        db.session.add(model)
        db.session.commit()
        return model

    @classmethod
    def update(cls, model_id: int, data: dict) -> Optional[FormatModel]:
        """Update an existing model by id."""
        model = cls.get_by_id(model_id)
        if not model:
            return None

        for key in [
            "alias",
            "provider",
            "name",
            "base_url",
            "api_key",
            "context_length",
            "enabled",
        ]:
            if key in data:
                setattr(model, key, data[key])

        model.updated_at = datetime.utcnow()
        db.session.commit()
        return model

    @classmethod
    def delete(cls, model_id: int) -> bool:
        """Delete a model by id. Returns True if deleted, False if not found."""
        model = cls.get_by_id(model_id)
        if not model:
            return False
        db.session.delete(model)
        db.session.commit()
        return True

    @classmethod
    def toggle_enabled(cls, model_id: int) -> Optional[FormatModel]:
        """Toggle the enabled status of a model."""
        model = cls.get_by_id(model_id)
        if not model:
            return None
        model.enabled = not model.enabled
        model.updated_at = datetime.utcnow()
        db.session.commit()
        return model

    @classmethod
    def get_for_provider(cls, provider: str) -> list:
        """Get models for a specific provider type."""
        return FormatModel.query.filter_by(provider=provider).all()

    @classmethod
    def get_openai_compatible(cls) -> list:
        """Get all openai-compatible (local) models."""
        return FormatModel.query.filter_by(provider="openai-compatible").all()
