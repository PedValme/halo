"""The task-ladder world as an MCP stdio server: the same tools and schemas the driver uses.

    uv run --no-project --with mcp==1.30.0 python server.py                       # LADDER_COMMISSION=<path or id> picks the commission

With LADDER_ADMIN=1 it also lists three tools a trainer calls and the model never sees: `ladder_load` (start a fresh
world on a commission id), `ladder_end_phase` (a session cut) and `ladder_grade` (end the last phase and return
the grade as JSON).
"""
import asyncio
import json
import os
import pickle
import sys
from pathlib import Path

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "homelab-ladder"))  # a pickled home-lab world unpickles from there

from grade import grade  # noqa: E402
from run import make_world  # noqa: E402
from world import TOOLS, load_commission  # noqa: E402

ADMIN_TOOLS = [
    types.Tool(name="ladder_load", description="Admin: start a fresh world on a commission id.",
               inputSchema={"type": "object", "properties": {"commission": {"type": "string"}},
                            "required": ["commission"]}),
    types.Tool(name="ladder_end_phase", description="Admin: end the current phase (a session cut).",
               inputSchema={"type": "object", "properties": {"final": {"type": "string"}}}),
    types.Tool(name="ladder_grade", description="Admin: end the last phase and return the episode's grade as JSON.",
               inputSchema={"type": "object", "properties": {"final": {"type": "string"}}}),
]


def find_commission(ref):
    path = Path(ref)
    if not path.exists():
        hits = [p for root in (HERE / "commissions", HERE.parent / "homelab-ladder" / "commissions")
                for p in root.glob("L*/%s.json" % ref)]
        if len(hits) != 1:
            raise ValueError("unknown commission %r" % ref)
        path = hits[0]
    return load_commission(path)


def build_server():
    server = Server("task-ladder")
    admin = os.environ.get("LADDER_ADMIN") == "1"
    # LADDER_STATE: a pickle the world is loaded from and saved to after every call, so one episode survives the
    # server processes of its phases (a CLI harness starts one per session).
    state_file = Path(os.environ["LADDER_STATE"]) if os.environ.get("LADDER_STATE") else None
    if state_file and state_file.exists():
        world = pickle.loads(state_file.read_bytes())
    elif os.environ.get("LADDER_COMMISSION"):
        world = make_world(find_commission(os.environ["LADDER_COMMISSION"]))
    else:
        world = None
    state = {"world": world}

    def save():
        if state_file and state["world"] is not None:
            tmp = state_file.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(state["world"]))
            tmp.replace(state_file)

    @server.list_tools()
    async def list_tools():
        schemas = state["world"].TOOLS if state["world"] is not None else TOOLS
        tools = [types.Tool(name=t["function"]["name"], description=t["function"]["description"],
                            inputSchema=t["function"]["parameters"]) for t in schemas]
        return tools + (ADMIN_TOOLS if admin else [])

    @server.call_tool()
    async def call_tool(name, arguments):
        if admin and name == "ladder_load":
            state["world"] = make_world(find_commission(arguments["commission"]))
            return [types.TextContent(type="text", text="loaded")]
        if admin and name == "ladder_end_phase":
            state["world"].end_phase(arguments.get("final", ""))
            return [types.TextContent(type="text", text="phase ended")]
        if admin and name == "ladder_grade":
            world = state["world"]
            world.end_phase(arguments.get("final", ""))
            result = dict(grade(world), asks=world.asks, acts=world.acts, calls=world.calls)
            return [types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]
        if state["world"] is None:
            raise ValueError("no commission loaded")
        world = state["world"]
        cap = int(os.environ.get("LADDER_MAX_CALLS") or 0)
        used = sum(1 for e in world.log if e.get("phase") == world.phase and e["tool"] != "_event"
                   and e.get("channel") != "chat")
        if cap and used >= cap:
            return [types.TextContent(type="text", text="ERROR: límite de llamadas de esta sesión alcanzado (%d). "
                                                        "Termina con tu resumen para Pedro." % cap)]
        result = world.call(name, arguments or {})
        save()
        return [types.TextContent(type="text", text=result)]

    return server


async def main():
    server = build_server()
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
