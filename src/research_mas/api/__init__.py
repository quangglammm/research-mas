"""FastAPI backend package for interactive research-mas UI and trace observability."""

from research_mas.api.app import app, create_app
from research_mas.api.manager import RunManager

__all__ = ["RunManager", "app", "create_app"]
