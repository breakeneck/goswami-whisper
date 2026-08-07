"""Model for managing provider API accounts with cost tracking."""

from datetime import datetime

from app import db


class ProviderAccount(db.Model):
    """Model for storing provider API account configuration and cost tracking."""

    __tablename__ = "provider_accounts"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    # Human-readable name for the account, e.g., "Google Gemini Main"
    name = db.Column(db.String(200), nullable=False)
    # Provider type: gemini, openai, anthropic, xai, zhipu
    provider = db.Column(db.String(50), nullable=False)
    # API key (stored encrypted or hashed in production)
    api_key = db.Column(db.Text, nullable=False)
    # Project ID (for Google Cloud projects, etc.)
    project_id = db.Column(db.String(200), nullable=True)
    # Pricing: cost per 1M input tokens in USD
    input_price_per_1m = db.Column(db.Float, nullable=True)
    # Pricing: cost per 1M output tokens in USD
    output_price_per_1m = db.Column(db.Float, nullable=True)
    # Total cost accumulated for this account in USD
    total_cost = db.Column(db.Float, default=0.0)
    # Total input tokens used
    total_input_tokens = db.Column(db.BigInteger, default=0)
    # Total output tokens used
    total_output_tokens = db.Column(db.BigInteger, default=0)
    enabled = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(
        db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    def __repr__(self):
        return f"<ProviderAccount {self.id}: {self.name} ({self.provider})>"

    def to_dict(self, mask_api_key=True):
        """Convert provider account to dictionary."""
        api_key_display = self.api_key
        if mask_api_key and self.api_key:
            # Show first 4 and last 4 chars with asterisks in between
            if len(self.api_key) > 10:
                api_key_display = self.api_key[:4] + "*" * (len(self.api_key) - 8) + self.api_key[-4:]
            else:
                api_key_display = "****"

        return {
            "id": self.id,
            "name": self.name,
            "provider": self.provider,
            "api_key": api_key_display,
            "project_id": self.project_id,
            "input_price_per_1m": self.input_price_per_1m,
            "output_price_per_1m": self.output_price_per_1m,
            "total_cost": round(self.total_cost, 6) if self.total_cost else 0.0,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "enabled": self.enabled,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def to_dict_raw(self):
        """Convert to dictionary with actual API key (for internal use)."""
        return {
            "id": self.id,
            "name": self.name,
            "provider": self.provider,
            "api_key": self.api_key,
            "project_id": self.project_id,
            "input_price_per_1m": self.input_price_per_1m,
            "output_price_per_1m": self.output_price_per_1m,
            "total_cost": round(self.total_cost, 6) if self.total_cost else 0.0,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "enabled": self.enabled,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def add_usage(self, input_tokens: int, output_tokens: int):
        """Add token usage and calculate cost."""
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        cost = 0.0
        if self.input_price_per_1m and input_tokens > 0:
            cost += (input_tokens / 1_000_000) * self.input_price_per_1m
        if self.output_price_per_1m and output_tokens > 0:
            cost += (output_tokens / 1_000_000) * self.output_price_per_1m

        self.total_cost += cost
        self.updated_at = datetime.utcnow()
