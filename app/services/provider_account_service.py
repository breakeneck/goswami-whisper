"""Service for managing provider API accounts with cost tracking."""

from datetime import datetime
from typing import Optional

from app import db
from app.models.provider_account import ProviderAccount


class ProviderAccountService:
    """CRUD service for ProviderAccount records."""

    @classmethod
    def get_all(cls) -> list:
        """Return all provider accounts."""
        return ProviderAccount.query.order_by(ProviderAccount.provider, ProviderAccount.name).all()

    @classmethod
    def get_by_id(cls, account_id: int) -> Optional[ProviderAccount]:
        """Return a single ProviderAccount by id, or None."""
        return ProviderAccount.query.get(account_id)

    @classmethod
    def get_by_provider(cls, provider: str) -> list:
        """Get all accounts for a specific provider."""
        return ProviderAccount.query.filter_by(provider=provider).all()

    @classmethod
    def get_enabled_by_provider(cls, provider: str) -> list:
        """Get all enabled accounts for a specific provider."""
        return ProviderAccount.query.filter_by(provider=provider, enabled=True).all()

    @classmethod
    def create_or_update(cls, data: dict) -> ProviderAccount:
        """Create a new account or update if name+provider already exists."""
        existing = ProviderAccount.query.filter_by(
            name=data["name"], provider=data["provider"]
        ).first()
        if existing:
            existing.provider = data.get("provider", existing.provider)
            if "api_key" in data and data["api_key"]:
                existing.api_key = data["api_key"]
            existing.project_id = data.get("project_id", existing.project_id)
            existing.input_price_per_1m = data.get("input_price_per_1m", existing.input_price_per_1m)
            existing.output_price_per_1m = data.get("output_price_per_1m", existing.output_price_per_1m)
            existing.enabled = data.get("enabled", existing.enabled)
            existing.updated_at = datetime.utcnow()
            db.session.commit()
            return existing

        account = ProviderAccount(
            name=data["name"],
            provider=data["provider"],
            api_key=data["api_key"],
            project_id=data.get("project_id"),
            input_price_per_1m=data.get("input_price_per_1m"),
            output_price_per_1m=data.get("output_price_per_1m"),
            enabled=data.get("enabled", True),
        )
        db.session.add(account)
        db.session.commit()
        return account

    @classmethod
    def update(cls, account_id: int, data: dict) -> Optional[ProviderAccount]:
        """Update an existing account by id."""
        account = cls.get_by_id(account_id)
        if not account:
            return None

        for key in [
            "name", "provider", "api_key", "project_id",
            "input_price_per_1m", "output_price_per_1m", "enabled"
        ]:
            if key in data:
                setattr(account, key, data[key])

        account.updated_at = datetime.utcnow()
        db.session.commit()
        return account

    @classmethod
    def delete(cls, account_id: int) -> bool:
        """Delete an account by id. Returns True if deleted, False if not found."""
        account = cls.get_by_id(account_id)
        if not account:
            return False
        db.session.delete(account)
        db.session.commit()
        return True

    @classmethod
    def toggle_enabled(cls, account_id: int) -> Optional[ProviderAccount]:
        """Toggle the enabled status of an account."""
        account = cls.get_by_id(account_id)
        if not account:
            return None
        account.enabled = not account.enabled
        account.updated_at = datetime.utcnow()
        db.session.commit()
        return account

    @classmethod
    def record_usage(cls, account_id: int, input_tokens: int, output_tokens: int) -> Optional[float]:
        """Record token usage for an account and return the cost incurred."""
        account = cls.get_by_id(account_id)
        if not account:
            return None
        cost = 0.0
        if account.input_price_per_1m and input_tokens > 0:
            cost += (input_tokens / 1_000_000) * account.input_price_per_1m
        if account.output_price_per_1m and output_tokens > 0:
            cost += (output_tokens / 1_000_000) * account.output_price_per_1m
        account.add_usage(input_tokens, output_tokens)
        db.session.commit()
        return cost

    @classmethod
    def get_default_for_provider(cls, provider: str) -> Optional[ProviderAccount]:
        """Get the first enabled account for a provider."""
        return ProviderAccount.query.filter_by(provider=provider, enabled=True).first()
