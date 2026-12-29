import os


class FactoryError(Exception):
    """A run cannot continue: red baseline, a stage out of attempts, a missing key, nothing to deliver."""


def require_env(name: str) -> str:
    """The value of an environment variable the run cannot do without. Blank counts as unset."""
    value = os.environ.get(name)
    if not value:
        raise FactoryError(f"environment variable {name} is not set")
    return value
