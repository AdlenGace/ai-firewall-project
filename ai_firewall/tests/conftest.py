"""Pytest configuration — register custom marks."""
import pytest

def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: marks tests that require a live Ollama instance (deselect with -m 'not integration')"
    )
