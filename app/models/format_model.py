"""Model for managing format LLM models in the database."""

from datetime import datetime

from app import db


class FormatModel(db.Model):
    """Model for storing format LLM configuration."""

    __tablename__ = "format_models"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    alias = db.Column(db.String(200), nullable=False)
    provider = db.Column(db.String(50), nullable=False)
    name = db.Column(db.String(200), nullable=False)
    base_url = db.Column(db.String(500), nullable=True)
    api_key = db.Column(db.Text, nullable=True)
    context_length = db.Column(db.Integer, nullable=True)
    enabled = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(
        db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    def __repr__(self):
        return f"<FormatModel {self.id}: {self.alias} ({self.provider})>"

    def to_dict(self):
        """Convert format model to dictionary."""
        return {
            "id": self.id,
            "alias": self.alias,
            "provider": self.provider,
            "name": self.name,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "context_length": self.context_length,
            "enabled": self.enabled,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
