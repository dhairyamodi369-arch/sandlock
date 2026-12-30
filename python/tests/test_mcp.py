# SPDX-License-Identifier: Apache-2.0
"""Tests for sandlock.mcp — deny-by-default capability model."""

from __future__ import annotations

import pytest
from types import SimpleNamespace

from sandlock.sandbox import Sandbox
from sandlock.mcp._policy import policy_for_tool, capabilities_from_mcp_tool


class TestDenyByDefault:

    def test_no_capabilities(self):
        policy = policy_for_tool(workspace="/tmp/ws")
        assert policy.fs_writable == []
        assert "/tmp/ws" in policy.fs_readable
        assert policy.net_allow == []
        assert policy.net_allow_bind == []

    def test_empty_capabilities(self):
        policy = policy_for_tool(workspace="/tmp/ws", capabilities={})
        assert policy.fs_writable == []
        assert policy.net_allow == []


class TestCapabilities:

    def test_fs_writable(self):
        policy = policy_for_tool(
            workspace="/tmp/ws",
            capabilities={"fs_writable": ["/tmp/ws"]},
        )
        assert "/tmp/ws" in policy.fs_writable

    def test_net_allow(self):
        policy = policy_for_tool(
            workspace="/tmp/ws",
            capabilities={"net_allow": ["api.google.com:443"]},
        )
        assert "api.google.com:443" in policy.net_allow

    def test_max_memory(self):
        policy = policy_for_tool(
            workspace="/tmp/ws",
            capabilities={"max_memory": "512M"},
        )
        assert policy.max_memory == "512M"

    def test_multiple(self):
        policy = policy_for_tool(
            workspace="/tmp/ws",
            capabilities={
                "fs_writable": ["/data"],
                "net_allow": ["api.example.com:443", ":8080"],
                "max_memory": "256M",
            },
        )
        assert policy.fs_writable == ["/data"]
        assert "api.example.com:443" in policy.net_allow
        assert ":8080" in policy.net_allow
        assert policy.max_memory == "256M"

    def test_unknown_field_ignored(self):
        policy = policy_for_tool(
            workspace="/tmp/ws",
            capabilities={"not_a_real_field": True},
        )
        assert not hasattr(policy, "not_a_real_field")


class TestCapabilitiesFromMcpTool:

    def _tool(self, annotations=None, meta=None):
        t = SimpleNamespace(name="t", annotations=annotations)
        if meta is not None:
            t.meta = meta
        return t

    def test_from_annotations(self):
        tool = self._tool({"sandlock:net_allow": ["api.example.com:443"]})
        caps = capabilities_from_mcp_tool(tool)
        assert caps == {"net_allow": ["api.example.com:443"]}

    def test_from_meta(self):
        tool = self._tool(meta={"sandlock:max_memory": "128M"})
        caps = capabilities_from_mcp_tool(tool)
        assert caps == {"max_memory": "128M"}

    def test_standard_hints_ignored(self):
        tool = self._tool({"readOnlyHint": True, "openWorldHint": True})
        caps = capabilities_from_mcp_tool(tool)
        assert caps == {}

    def test_unknown_sandlock_key_ignored(self):
        tool = self._tool({"sandlock:fake_field": True})
        caps = capabilities_from_mcp_tool(tool)
        assert caps == {}

    def test_pydantic_model_annotations(self):
        class FakeAnn:
            def model_dump(self, exclude_none=False):
                return {"sandlock:fs_writable": ["/data"]}

        tool = self._tool(FakeAnn())
        caps = capabilities_from_mcp_tool(tool)
        assert caps == {"fs_writable": ["/data"]}

    def test_none_annotations(self):
        tool = self._tool(None)
        caps = capabilities_from_mcp_tool(tool)
        assert caps == {}

    def test_meta_overrides_annotations(self):
        """meta wins over annotations for same key."""
        tool = self._tool(
            {"sandlock:net_allow": ["foo.com:80"]},
            {"sandlock:net_allow": ["foo.com:443"]},
        )
        caps = capabilities_from_mcp_tool(tool)
        assert caps == {"net_allow": ["foo.com:443"]}


class TestServerCliOptions:

    def test_defaults_unchanged(self, tmp_path):
        pytest.importorskip("mcp")
        from sandlock.mcp.server import create_server

        _, sandbox = create_server(str(tmp_path))
        assert sandbox._timeout == 30.0
        assert set(sandbox.tools) == {
            "shell", "python", "read_file", "write_file", "list_files",
        }
        assert sandbox.get_policy("python").max_memory == "256M"
        assert sandbox.get_policy("shell").max_memory is None
        assert sandbox.get_policy("read_file").max_memory is None

    def test_timeout_and_max_memory_applied(self, tmp_path):
        pytest.importorskip("mcp")
        from sandlock.mcp.server import create_server

        _, sandbox = create_server(
            str(tmp_path),
            timeout=65.0,
            max_memory="512M",
        )
        assert sandbox._timeout == 65.0
        for name in sandbox.tools:
            assert sandbox.get_policy(name).max_memory == "512M"

    def test_tools_filters_listed_and_callable(self, tmp_path):
        import asyncio
        pytest.importorskip("mcp")
        from mcp import types
        from sandlock.mcp.server import create_server

        server, sandbox = create_server(
            str(tmp_path),
            tools=["read_file", "list_files"],
        )
        assert set(sandbox.tools) == {"read_file", "list_files"}

        list_handler = server.request_handlers[types.ListToolsRequest]
        listed = asyncio.run(list_handler(types.ListToolsRequest()))
        assert [t.name for t in listed.root.tools] == ["read_file", "list_files"]

        with pytest.raises(KeyError):
            asyncio.run(sandbox.call_tool("shell", {"command": "echo hi"}))

    def test_unknown_tool_raises_with_valid_names(self, tmp_path):
        pytest.importorskip("mcp")
        from sandlock.mcp.server import create_server

        with pytest.raises(ValueError) as exc_info:
            create_server(str(tmp_path), tools=["read_file", "nope"])
        msg = str(exc_info.value)
        assert "nope" in msg
        for valid in ("shell", "python", "read_file", "write_file", "list_files"):
            assert valid in msg

    def test_worker_injects_timeout_into_shell(self, monkeypatch):
        import subprocess
        from sandlock.mcp import _builtins, _worker

        seen = {}

        def fake_run(cmd, **kwargs):
            seen["timeout"] = kwargs["timeout"]
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        rc = _worker.main([
            "--timeout", "45",
            _builtins.__name__, "shell", '{"command": "echo ok"}',
        ])
        assert rc == 0
        assert seen["timeout"] == 45.0

    def test_help_lists_new_options(self, capsys):
        import sys
        pytest.importorskip("mcp")
        from sandlock.mcp import server

        old_argv = sys.argv
        sys.argv = ["sandlock-mcp", "--help"]
        try:
            with pytest.raises(SystemExit) as exc:
                server.main()
            assert exc.value.code == 0
        finally:
            sys.argv = old_argv

        out = capsys.readouterr().out
        assert "--timeout" in out
        assert "--max-memory" in out
        assert "--tools" in out

