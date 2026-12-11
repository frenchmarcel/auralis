# -*- coding: utf-8 -*-
"""The Auralis MCP server: the workspace tools over stdio, with the official MCP Python SDK."""
import argparse
import functools
import io
import json
import os
import sys
from typing import Any, Dict, List, Optional

from .workspace import TERMINAL, ToolError, Workspace, doc_pages, doc_text

INSTALL_HINT = 'pip install -e ".[mcp]" (Python 3.10 or later), or pip install mcp'

TOOLS = ("server_info", "list_files", "read_docs", "load_model", "check_model",
         "search_materials", "get_material", "build_room", "update_room", "list_rooms",
         "describe_room", "generate_room", "estimate_run", "run_simulation", "run_status",
         "list_runs", "cancel_run", "get_results", "measure_ir", "auralize")

INSTRUCTIONS = """Auralis simulates the acoustics of rooms and outdoor scenes (wave solver below a transition \
frequency, image sources and rays above) and renders binaural responses.
Typical session: server_info; search_materials; build_room (a shoebox or a model file of the \
working directory, a material per layer, sources and receivers); describe_room; estimate_run; \
run_simulation (survey mode is fast on a CPU; default mode adds the wave solver); run_status \
until done; get_results (ISO 3382 parameters per octave, STI); auralize (a WAV to listen to).
Every path is relative to the working directory; nothing outside it can be read or written. \
Never adjust materials until a result matches a measurement: take them from the library or \
from data about the real material."""


def sdk():
    """(server class, Context class, stdio_server) of the installed MCP SDK (2.x or 1.x)."""
    try:
        from mcp.server.mcpserver import Context, MCPServer as Server
    except ImportError:
        try:
            from mcp.server.fastmcp import Context, FastMCP as Server
        except ImportError as exc:
            raise ImportError("the MCP Python SDK is not installed (%s): %s"
                              % (exc, INSTALL_HINT))
    from mcp.server.stdio import stdio_server
    return Server, Context, stdio_server


def sdk_errors():
    """(tool error, resource error) classes of the SDK: their messages reach the client,
    while any other exception counts as a crash and reaches it as a generic message."""
    try:
        from mcp.server.mcpserver.exceptions import ResourceError, ToolError as SdkToolError
    except ImportError:
        from mcp.server.fastmcp.exceptions import ResourceError, ToolError as SdkToolError
    return SdkToolError, ResourceError


# Errors whose message says what to change in the call; anything else is a bug.
EXPECTED = (ValueError, KeyError, FileNotFoundError, ImportError)


def _message(exc):
    return str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)


def _tool(fn, error):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except EXPECTED as exc:
            raise error(_message(exc)) from exc
    return call


def build_server(ws):
    """An MCP server object exposing the tools and resources of the workspace `ws`."""
    import anyio
    Server, Context, _ = sdk()
    tool_error, resource_error = sdk_errors()
    srv = Server("auralis", instructions=INSTRUCTIONS)
    for name in TOOLS:
        if name != "run_simulation":
            srv.add_tool(_tool(getattr(ws, name), tool_error), name=name)

    async def run_simulation(room: Optional[str] = None, manifest: Optional[str] = None,
                             mode: str = "survey", engine: Optional[Dict[str, Any]] = None,
                             pairs: Optional[List[List[str]]] = None, wait: bool = False,
                             timeout_s: float = 600.0, ctx: Context = None) -> Dict[str, Any]:
        try:
            st = ws.run_simulation(room, manifest, mode, engine, pairs, wait=False)
        except EXPECTED as exc:
            raise tool_error(_message(exc)) from exc
        if not wait:
            return st
        with anyio.move_on_after(float(timeout_s)):
            while st["state"] not in TERMINAL:
                await anyio.sleep(0.5)
                st = ws.run_status(st["id"])
                if ctx is not None:
                    try:
                        await ctx.report_progress(100.0 * float(st.get("progress") or 0.0),
                                                  100.0, str(st.get("stage") or ""))
                    except Exception:          # noqa: BLE001  (a client may not track progress)
                        pass
        return st

    run_simulation.__doc__ = ws.run_simulation.__doc__ + (
        " While waiting, progress notifications report the stage.")
    srv.add_tool(run_simulation, name="run_simulation")

    @srv.resource("auralis://materials", name="materials", mime_type="application/json",
                  description="The material library: id, name, category, absorption per "
                              "octave 125 Hz-8 kHz, scattering, with the libraries' licences.")
    def materials_resource() -> str:
        try:
            return json.dumps(ws.material_library(), indent=1)
        except EXPECTED as exc:
            raise resource_error(_message(exc)) from exc

    @srv.resource("auralis://docs", name="docs", mime_type="text/markdown",
                  description="Index of the Auralis documentation pages.")
    def docs_index() -> str:
        try:
            pages = doc_pages()
        except OSError:
            pages = []
        if not pages:
            return "The documentation pages are not in this installation: " \
                   "https://auralis.readthedocs.io"
        return "\n".join(["# Auralis documentation", ""] +
                         ["- auralis://docs/%s" % p for p in pages])

    @srv.resource("auralis://docs/{section}/{page}", name="doc page", mime_type="text/markdown",
                  description="One page of the Auralis documentation, for example "
                              "auralis://docs/scripting/python-api.")
    def doc_page(section: str, page: str) -> str:
        try:
            return doc_text("%s/%s" % (section, page))
        except EXPECTED as exc:
            raise resource_error(_message(exc)) from exc

    return srv


def serve(ws):
    """Serve `ws` over stdin and stdout until the client closes the connection.

    The protocol keeps private copies of the standard streams. File descriptor 1 and
    sys.stdout then point at stderr, so that a print of the engine or of native code never
    corrupts the protocol stream."""
    import anyio
    _, _, stdio_server = sdk()
    srv = build_server(ws)
    low = getattr(srv, "_lowlevel_server", None) or getattr(srv, "_mcp_server", None)
    if low is None:
        print("[Auralis] WARNING: unknown MCP SDK layout: serving with its own stdio, without "
              "guarding stdout against stray prints.", file=sys.stderr, flush=True)
        srv.run("stdio")
        return
    wire_in = os.fdopen(os.dup(0), "rb")
    wire_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    sys.stdout = sys.stderr

    async def main():
        rd = anyio.wrap_file(io.TextIOWrapper(wire_in, encoding="utf-8", errors="replace"))
        wr = anyio.wrap_file(io.TextIOWrapper(wire_out, encoding="utf-8", newline="",
                                              write_through=True))
        async with stdio_server(rd, wr) as (r, w):
            await low.run(r, w, low.create_initialization_options())

    anyio.run(main)


def main(argv=None):
    """auralis mcp: serve the tools over stdio. Returns the exit status."""
    ap = argparse.ArgumentParser(
        prog="auralis mcp",
        description="Serve Auralis to an AI assistant with the Model Context Protocol, over "
                    "stdio. Every tool reads and writes inside the working directory only.")
    ap.add_argument("--root", required=True,
                    help="the working directory: models, rooms, runs and sounds live here")
    ap.add_argument("--local-materials", action="store_true",
                    help="also offer the local, licensed material libraries (Odeon). Their "
                         "data is then sent to the assistant: check that your licence allows it")
    ap.add_argument("--check", action="store_true",
                    help="print the working directory, the SDK and the tools, then exit")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        ws = Workspace(a.root, local_materials=a.local_materials)
    except ToolError as exc:
        print("auralis mcp: %s" % exc, file=sys.stderr)
        return 2
    try:
        sdk()
        sdk_note = None
    except ImportError as exc:
        sdk_note = str(exc)
    if a.check:
        print("root: %s" % ws.root)
        print("MCP SDK: %s" % ("MISSING: " + sdk_note if sdk_note else "installed"))
        print("local materials: %s" % ("on" if ws.local_materials else "off"))
        print("tools: %s" % ", ".join(TOOLS))
        print("resources: auralis://materials, auralis://docs, auralis://docs/{section}/{page}")
        return 0 if sdk_note is None else 1
    if sdk_note:
        print("auralis mcp: ERROR: %s" % sdk_note, file=sys.stderr)
        return 2
    print("[Auralis] MCP server on stdio, working directory %s" % ws.root, file=sys.stderr,
          flush=True)
    serve(ws)
    return 0
