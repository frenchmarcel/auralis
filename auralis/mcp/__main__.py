# -*- coding: utf-8 -*-
"""python -m auralis.mcp: the Auralis MCP server over stdio."""
import sys

from .server import main

sys.exit(main())
