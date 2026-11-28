"""shotseek - semantic search over video footage."""

__version__ = "0.1.0"


def main() -> None:
    """Console entry point (pyproject: shotseek = "shotseek:main")."""
    from shotseek.cli import app

    app()
