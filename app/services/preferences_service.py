"""Service for managing user preferences stored in INI file."""

import configparser
import os


class PreferencesService:
    """Service for saving and loading user preferences to/from INI file."""

    PREFERENCES_FILE = "preferences.ini"
    SECTION_TRANSCRIBE = "transcribe"
    SECTION_FORMAT = "format"
    SECTION_PROMPT = "prompt"

    @classmethod
    def _get_preferences_path(cls):
        """Get the full path to the preferences file."""
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        return os.path.join(base_dir, cls.PREFERENCES_FILE)

    @classmethod
    def _load_config(cls):
        """Load the config parser with existing preferences."""
        config = configparser.ConfigParser()
        path = cls._get_preferences_path()
        if os.path.exists(path):
            config.read(path)
        return config

    @classmethod
    def _save_config(cls, config):
        """Save config to the preferences file."""
        path = cls._get_preferences_path()
        with open(path, "w") as f:
            config.write(f)

    @classmethod
    def get_transcribe_preferences(cls):
        """Get last used transcribe provider and model."""
        config = cls._load_config()
        if config.has_section(cls.SECTION_TRANSCRIBE):
            return {
                "provider": config.get(
                    cls.SECTION_TRANSCRIBE, "provider", fallback="whisper"
                ),
                "model": config.get(cls.SECTION_TRANSCRIBE, "model", fallback="base"),
            }
        return {"provider": "whisper", "model": "base"}

    @classmethod
    def set_transcribe_preferences(cls, provider, model):
        """Save transcribe provider and model preferences."""
        config = cls._load_config()
        if not config.has_section(cls.SECTION_TRANSCRIBE):
            config.add_section(cls.SECTION_TRANSCRIBE)
        config.set(cls.SECTION_TRANSCRIBE, "provider", provider)
        config.set(cls.SECTION_TRANSCRIBE, "model", model)
        cls._save_config(config)

    @classmethod
    def get_format_preferences(cls):
        """Get last used format provider and model."""
        config = cls._load_config()
        if config.has_section(cls.SECTION_FORMAT):
            result = {
                "provider": config.get(
                    cls.SECTION_FORMAT, "provider", fallback="anthropic"
                ),
                "model": config.get(cls.SECTION_FORMAT, "model", fallback=""),
            }
            model_id = config.get(cls.SECTION_FORMAT, "model_id", fallback=None)
            if model_id:
                result["model_id"] = int(model_id)
            else:
                # Try to find model_id from provider+model, then by name only
                from app import db as _db
                from app.models.format_model import FormatModel

                with _db.session.no_autoflush:
                    fmt = FormatModel.query.filter_by(
                        provider=result["provider"], name=result["model"]
                    ).first()
                if not fmt and result["model"]:
                    with _db.session.no_autoflush:
                        fmt = FormatModel.query.filter_by(
                            name=result["model"], enabled=True
                        ).first()
                if fmt:
                    result["model_id"] = fmt.id
            return result
        return {"provider": "anthropic", "model": ""}

    @classmethod
    def set_format_preferences(cls, provider, model):
        """Save format provider and model preferences."""
        config = cls._load_config()
        if not config.has_section(cls.SECTION_FORMAT):
            config.add_section(cls.SECTION_FORMAT)
        config.set(cls.SECTION_FORMAT, "provider", provider)
        config.set(cls.SECTION_FORMAT, "model", model)
        # Clear model_id when using legacy provider+model
        if config.has_option(cls.SECTION_FORMAT, "model_id"):
            config.remove_option(cls.SECTION_FORMAT, "model_id")
        cls._save_config(config)

    @classmethod
    def set_format_preferences_by_model_id(cls, model_id):
        """Save format preferences by model_id."""
        config = cls._load_config()
        if not config.has_section(cls.SECTION_FORMAT):
            config.add_section(cls.SECTION_FORMAT)
        config.set(cls.SECTION_FORMAT, "model_id", str(model_id))
        cls._save_config(config)

    @classmethod
    def get_all_preferences(cls):
        """Get all preferences."""
        return {
            "transcribe": cls.get_transcribe_preferences(),
            "format": cls.get_format_preferences(),
        }

    @classmethod
    def get_system_prompt(cls):
        """Get custom system prompt for formatting."""
        config = cls._load_config()
        if config.has_section(cls.SECTION_PROMPT):
            return config.get(cls.SECTION_PROMPT, "system_prompt", fallback=None)
        return None

    @classmethod
    def set_system_prompt(cls, prompt):
        """Save custom system prompt for formatting."""
        config = cls._load_config()
        if not config.has_section(cls.SECTION_PROMPT):
            config.add_section(cls.SECTION_PROMPT)
        config.set(cls.SECTION_PROMPT, "system_prompt", prompt)
        cls._save_config(config)

    @classmethod
    def clear_system_prompt(cls):
        """Clear custom system prompt (revert to default)."""
        config = cls._load_config()
        if config.has_section(cls.SECTION_PROMPT):
            config.remove_section(cls.SECTION_PROMPT)
            cls._save_config(config)

    @classmethod
    def get_prompt_history(cls):
        """Get prompt history list."""
        config = cls._load_config()
        history = []
        if config.has_section(cls.SECTION_PROMPT):
            # Read history items (stored as numbered keys)
            import json

            history_json = config.get(cls.SECTION_PROMPT, "history", fallback="[]")
            try:
                history = json.loads(history_json)
            except:
                history = []
        return history

    @classmethod
    def _save_prompt_history(cls, history):
        """Save prompt history list."""
        import json

        config = cls._load_config()
        if not config.has_section(cls.SECTION_PROMPT):
            config.add_section(cls.SECTION_PROMPT)
        config.set(cls.SECTION_PROMPT, "history", json.dumps(history))
        cls._save_config(config)

    @classmethod
    def add_prompt_to_history(cls, prompt: str, name: str = None):
        """Add current prompt to history before updating."""
        if not prompt:
            return
        import json
        from datetime import datetime

        history = cls.get_prompt_history()
        # Create entry with timestamp
        entry = {
            "prompt": prompt,
            "name": name or f"Prompt {len(history) + 1}",
            "timestamp": datetime.now().isoformat(),
        }
        # Add to beginning of list
        history.insert(0, entry)
        # Keep only last 20 entries
        history = history[:20]
        cls._save_prompt_history(history)

    @classmethod
    def get_prompt_from_history(cls, index: int):
        """Get prompt from history by index."""
        history = cls.get_prompt_history()
        if 0 <= index < len(history):
            return history[index]["prompt"]
        return None

    @classmethod
    def delete_prompt_from_history(cls, index: int):
        """Delete prompt from history by index."""
        history = cls.get_prompt_history()
        if 0 <= index < len(history):
            history.pop(index)
            cls._save_prompt_history(history)
            return True
        return False
