"""Use the same Linux event loop for MCP integration tests and CLI execution."""

import uvloop


def pytest_asyncio_loop_factories():
    return {"uvloop": uvloop.new_event_loop}
