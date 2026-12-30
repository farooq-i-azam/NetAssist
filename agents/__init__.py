"""Independent specialized agents and the optional LangGraph workflow."""

# Shared by the Python API and the CLI without importing the model backend.
DEFAULT_REPORT_TOKENS = 1024
DEFAULT_TOOL_TOKENS = 512
TOOL_TOKEN_OPTIONS = (128, 256, 512, 1024)
DEFAULT_LLM_TIMEOUT = 600
