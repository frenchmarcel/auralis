# -*- coding: utf-8 -*-
"""Auralis over the Model Context Protocol: `Workspace` holds the tools, `main` serves them."""
from .workspace import ToolError, Workspace

__all__ = ["ToolError", "Workspace", "main"]


def main(argv=None):
    """auralis mcp: serve the tools over stdio (needs the MCP SDK, the [mcp] extra)."""
    from .server import main as _main
    return _main(argv)
