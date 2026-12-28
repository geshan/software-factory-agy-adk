"""Software Factory ADK package discovery exports."""

try:
    from .agent import app, root_agent
    from . import agent
except ModuleNotFoundError as exc:
    if exc.name != "software_factory.agent":
        raise
