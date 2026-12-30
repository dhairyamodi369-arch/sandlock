# SPDX-License-Identifier: Apache-2.0
"""Standalone MCP server with sandboxed tool execution.

Provides shell, Python, and file tools — each running in a per-call
Landlock + seccomp sandbox.  No Docker required.

Local (stdio) usage::

    sandlock-mcp --workspace /tmp/sandbox

Remote (SSE) usage::

    sandlock-mcp --transport sse --host 0.0.0.0 --port 8080 --workspace /tmp/sandbox

Configure in Claude Desktop / Cursor:

Local::

    {
      "mcpServers": {
        "sandlock": {
          "command": "sandlock-mcp",
          "args": ["--workspace", "/tmp/sandbox"]
        }
      }
    }

Remote::

    {
      "mcpServers": {
        "sandlock": {
          "url": "http://remote-host:8080/sse"
        }
      }
    }
"""

from __future__ import annotations

import argparse
import asyncio
import os
import tempfile

from mcp import types
from mcp.server.lowlevel.server import Server
from mcp.server.stdio import stdio_server

from ._builtins import shell, python, read_file, write_file, list_files
from ._sandbox import McpSandbox

# ---------------------------------------------------------------------------
# Tool definitions (name -> schema + sandbox registration info)
# ---------------------------------------------------------------------------

_TOOL_DEFS: list[dict] = [
    {
        "name": "shell",
        "func": shell,
        "description": (
            "Run a shell command in a sandboxed environment. "
            "No network access. Read-only filesystem except workspace."
        ),
        "capabilities_extra": lambda ws: {"fs_writable": [ws]},
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "python",
        "func": python,
        "description": (
            "Execute Python code and return stdout. "
            "No filesystem or network access."
        ),
        "capabilities_extra": lambda ws: {"max_memory": "256M"},
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute",
                },
            },
            "required": ["code"],
        },
    },
    {
        "name": "read_file",
        "func": read_file,
        "description": "Read a file from the workspace. Path is relative to workspace root.",
        "capabilities_extra": lambda ws: {},
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "func": write_file,
        "description": "Write content to a file in the workspace. Creates parent directories.",
        "capabilities_extra": lambda ws: {"fs_writable": [ws]},
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path",
                },
                "content": {
                    "type": "string",
                    "description": "File content to write",
                },
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "list_files",
        "func": list_files,
        "description": "List files and directories in the workspace.",
        "capabilities_extra": lambda ws: {},
        "input_schema": {
            "type": "object",
            "properties": {
                "subdir": {
                    "type": "string",
                    "description": "Subdirectory to list (optional, default: workspace root)",
                    "default": "",
                },
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Server setup
# ---------------------------------------------------------------------------


_VALID_TOOL_NAMES: tuple[str, ...] = tuple(td["name"] for td in _TOOL_DEFS)


def _parse_tools(raw: str) -> list[str]:
    """Parse a comma-separated --tools value into a list of tool names."""
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        valid = ", ".join(_VALID_TOOL_NAMES)
        raise ValueError(f"--tools must name at least one tool. Valid tools: {valid}")
    return names


def _select_tool_defs(tools: list[str] | None) -> list[dict]:
    """Validate and return the active tool definitions."""
    if tools is None:
        return list(_TOOL_DEFS)
    known = set(_VALID_TOOL_NAMES)
    unknown = [name for name in tools if name not in known]
    if unknown:
        valid = ", ".join(_VALID_TOOL_NAMES)
        bad = ", ".join(unknown)
        raise ValueError(f"Unknown tool(s): {bad}. Valid tools: {valid}")
    selected = set(tools)
    return [td for td in _TOOL_DEFS if td["name"] in selected]


def _register_tools(
    sandbox: McpSandbox,
    workspace: str,
    *,
    tool_defs: list[dict] | None = None,
    max_memory: str | None = None,
) -> None:
    """Register built-in tools on the McpSandbox."""
    for td in _TOOL_DEFS if tool_defs is None else tool_defs:
        caps = dict(td["capabilities_extra"](workspace))
        if max_memory is not None:
            caps["max_memory"] = max_memory
        sandbox.add_tool(
            td["name"],
            td["func"],
            description=td["description"],
            capabilities=caps,
            input_schema=td["input_schema"],
        )


def create_server(
    workspace: str,
    *,
    timeout: float = 30.0,
    max_memory: str | None = None,
    tools: list[str] | None = None,
) -> tuple[Server, McpSandbox]:
    """Create and configure the MCP server.

    Returns:
        (server, sandbox) tuple.
    """
    active_defs = _select_tool_defs(tools)
    os.makedirs(workspace, exist_ok=True)

    sandbox = McpSandbox(workspace=workspace, timeout=timeout)
    _register_tools(
        sandbox,
        workspace,
        tool_defs=active_defs,
        max_memory=max_memory,
    )

    server = Server(
        name="sandlock",
        instructions=(
            "Sandboxed tool execution server powered by sandlock. "
            "Each tool runs in an isolated Landlock + seccomp sandbox. "
            f"Workspace directory: {workspace}"
        ),
    )

    # -- list_tools handler --
    @server.list_tools()
    async def handle_list_tools() -> list[types.Tool]:
        listed = []
        for td in active_defs:
            listed.append(
                types.Tool(
                    name=td["name"],
                    description=td["description"],
                    inputSchema=td["input_schema"],
                )
            )
        return listed

    # -- call_tool handler --
    @server.call_tool()
    async def handle_call_tool(
        name: str, arguments: dict | None,
    ) -> list[types.TextContent]:
        try:
            result = await sandbox.call_tool(name, arguments)
            return [types.TextContent(type="text", text=result)]
        except KeyError:
            return [types.TextContent(
                type="text",
                text=f"Unknown tool: {name}",
            )]
        except Exception as e:
            return [types.TextContent(
                type="text",
                text=f"Error: {e}",
            )]

    return server, sandbox


async def _run_stdio(server: Server) -> None:
    """Run the server over stdio transport."""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream,
            server.create_initialization_options(),
        )


def _run_sse(server: Server, host: str, port: int) -> None:
    """Run the server over SSE transport (HTTP)."""
    try:
        from starlette.applications import Starlette
        from starlette.routing import Mount, Route
        import uvicorn
    except ImportError:
        raise SystemExit(
            "SSE transport requires extra dependencies.\n"
            "Install them with:  pip install 'sandlock[mcp-remote]'"
        )

    from mcp.server.sse import SseServerTransport

    sse = SseServerTransport("/messages/")

    async def handle_sse(request):
        async with sse.connect_sse(
            request.scope, request.receive, request._send,
        ) as (read_stream, write_stream):
            await server.run(
                read_stream, write_stream,
                server.create_initialization_options(),
            )

    app = Starlette(
        routes=[
            Route("/sse", endpoint=handle_sse),
            Mount("/messages/", app=sse.handle_post_message),
        ],
    )

    uvicorn.run(app, host=host, port=port)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sandlock MCP server — sandboxed tool execution",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help="Workspace directory (default: auto-created temp dir)",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="MCP transport (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to for SSE transport (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port to bind to for SSE transport (default: 8080)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Time limit in seconds per tool call (default: 30)",
    )
    parser.add_argument(
        "--max-memory",
        default=None,
        help="Memory limit applied to every tool, e.g. 512M",
    )
    parser.add_argument(
        "--tools",
        default=None,
        help=(
            "Comma-separated tools to enable (default: all). "
            f"Valid tools: {', '.join(_VALID_TOOL_NAMES)}"
        ),
    )
    args = parser.parse_args()

    selected_tools: list[str] | None = None
    if args.tools is not None:
        try:
            selected_tools = _parse_tools(args.tools)
            _select_tool_defs(selected_tools)
        except ValueError as exc:
            parser.error(str(exc))

    def run_with_workspace(workspace: str) -> None:
        server, _ = create_server(
            workspace,
            timeout=args.timeout,
            max_memory=args.max_memory,
            tools=selected_tools,
        )
        if args.transport == "sse":
            _run_sse(server, args.host, args.port)
        else:
            asyncio.run(_run_stdio(server))

    if args.workspace:
        run_with_workspace(os.path.abspath(args.workspace))
    else:
        with tempfile.TemporaryDirectory(prefix="sandlock-mcp-") as workspace:
            run_with_workspace(workspace)


if __name__ == "__main__":
    main()
