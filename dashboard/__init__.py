"""Dashboard module."""

from dashboard.api import app, set_engine
from dashboard.ui import get_dashboard_html, serve_dashboard

__all__ = [
    "app",
    "set_engine",
    "get_dashboard_html",
    "serve_dashboard",
]
