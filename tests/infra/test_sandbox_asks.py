"""Code in a sandbox asks its caller to run what only the caller may, and gets the answer."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from http import HTTPStatus
from pathlib import Path
from typing import Any

import pytest

from actant.infra.sandbox import AskHandler, AskServer, LocalSandbox, LocalSandboxProvider
from actant.infra.sandbox import Endpoint, SandboxRunner, SandboxSpec, asks, host
from actant.infra.sandbox.protocol import Ask, CallResponse, Route

TESTS = str(Path(__file__).parent)


async def double(args: dict[str, Any]) -> dict[str, int]:
    return {"twice": 2 * int(args["n"])}


async def broken(args: dict[str, Any]) -> None:
    raise ValueError(f"no {args['n']}")


ASKS: dict[str, AskHandler] = {"double": double, "broken": broken}


@pytest.fixture
async def sandbox(tmp_path: Path) -> AsyncIterator[LocalSandbox]:
    spec = SandboxSpec(services={"asker": "service_fixtures:Asker"}, env={"PYTHONPATH": TESTS})
    opened = await LocalSandboxProvider(tmp_path).open(spec, sandbox_id="asks")
    assert isinstance(opened, LocalSandbox)
    yield opened
    await opened.close()


async def _call(sandbox: LocalSandbox, method: str, **args: Any) -> CallResponse:
    async with SandboxRunner("asker") as runner:
        return await runner.call(method, args, key="k", sandbox=sandbox)


@pytest.mark.parametrize("method", ["in_a_thread", "in_a_subprocess"])
async def test_the_caller_answers_from_wherever_the_sandbox_asks(
    sandbox: LocalSandbox, method: str
) -> None:
    async with AskServer(sandbox, ASKS):
        here = await _call(sandbox, "here", name="double", n=4)
        assert json.loads(here.text) == {"twice": 8}, here
        there = await _call(sandbox, method, n=5)
        assert json.loads(there.text) == {"twice": 10}, there


async def test_a_failed_or_unserved_ask_fails_the_asker(sandbox: LocalSandbox) -> None:
    async with AskServer(sandbox, ASKS):
        failed = await _call(sandbox, "here", name="broken", n=1)
        assert failed.error and "ValueError: no 1" in failed.error
        unserved = await _call(sandbox, "here", name="triple", n=1)
        assert unserved.error and "no caller took it" in unserved.error


async def test_an_ask_between_calls_is_answered_while_served(sandbox: LocalSandbox) -> None:
    answered = asyncio.Event()

    async def noted(args: dict[str, Any]) -> dict[str, int]:
        answered.set()
        return await double(args)

    async with AskServer(sandbox, {"double": noted}):
        assert (await _call(sandbox, "ask_later", name="double", n=6)).text == "asking later"
        await asyncio.wait_for(answered.wait(), 5)  # no call is running
        later = await _call(sandbox, "asked_later")
    assert json.loads(later.text) == {"twice": 12}, later


async def test_closing_lets_a_taken_ask_finish_within_its_bound(sandbox: LocalSandbox) -> None:
    started = asyncio.Event()

    async def slow(args: dict[str, Any]) -> dict[str, int]:
        started.set()
        await asyncio.sleep(0.5)
        return await double(args)

    server = AskServer(sandbox, {"double": slow}, drain_s=5)
    await server.start()
    asking = asyncio.create_task(_call(sandbox, "here", name="double", n=7))
    await asyncio.wait_for(started.wait(), 5)
    await server.aclose()
    assert json.loads((await asking).text) == {"twice": 14}


async def test_closing_cancels_a_handler_past_its_bound_and_fails_its_asker(
    sandbox: LocalSandbox,
) -> None:
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def stuck(args: dict[str, Any]) -> None:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    before = asyncio.all_tasks()
    server = AskServer(sandbox, {"double": stuck}, drain_s=0.2)
    await server.start()
    asking = asyncio.create_task(_call(sandbox, "here", name="double", n=1))
    await asyncio.wait_for(started.wait(), 5)
    began = time.monotonic()
    await server.aclose()
    assert time.monotonic() - began < 2
    assert cancelled.is_set()
    assert asyncio.all_tasks() - before == {asking}  # no poll or handler left behind
    stopped = await asyncio.wait_for(asking, 2)  # told now, not at its own timeout
    assert stopped.error and "the caller stopped serving" in stopped.error


async def test_closing_leaves_no_task_and_a_later_server_takes_the_asks(
    sandbox: LocalSandbox,
) -> None:
    before = asyncio.all_tasks()
    async with AskServer(sandbox, ASKS):
        await asyncio.sleep(0.2)  # its poll is waiting at the host
    assert asyncio.all_tasks() == before
    # the closed server's poll took nothing: the next one gets the ask
    async with AskServer(sandbox, ASKS):
        again = await _call(sandbox, "here", name="double", n=3)
    assert json.loads(again.text) == {"twice": 6}, again


@pytest.fixture
def quick_giving_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asks, "UNREACHABLE_S", 0.5)
    monkeypatch.setattr(asks, "POLL_BACKOFF_S", 0.05)


async def _listen(served: host.Host, port: int = 0) -> asyncio.Server:
    return await asyncio.start_server(served.connection, "127.0.0.1", port)


async def _hang_up(served: host.Host, server: asyncio.Server) -> None:
    server.close()
    for writer in list(served.writers):
        writer.close()
    await server.wait_closed()


@pytest.mark.usefixtures("quick_giving_up")
async def test_a_host_gone_for_good_stops_serving_once(caplog: pytest.LogCaptureFixture) -> None:
    served = host.Host({})
    listening = await _listen(served)
    before = asyncio.all_tasks()
    server = AskServer(Endpoint(f"http://127.0.0.1:{listening.sockets[0].getsockname()[1]}"), ASKS)
    await server.start()
    assert server.serving
    await _hang_up(served, listening)
    with caplog.at_level(logging.WARNING, logger=asks.__name__):
        for _ in range(40):
            if not server.serving:
                break
            await asyncio.sleep(0.05)
    assert not server.serving
    assert [r.levelname for r in caplog.records] == ["WARNING", "ERROR"]
    assert "stopped serving" in caplog.records[-1].getMessage()
    await server.aclose()  # still clean after the stop
    assert asyncio.all_tasks() == before


@pytest.mark.usefixtures("quick_giving_up")
async def test_a_brief_outage_recovers_and_keeps_serving() -> None:
    served = host.Host({})
    listening = await _listen(served)
    port = listening.sockets[0].getsockname()[1]
    async with AskServer(Endpoint(f"http://127.0.0.1:{port}"), ASKS) as server:
        await asyncio.sleep(0.1)
        await _hang_up(served, listening)
        await asyncio.sleep(0.2)  # shorter than UNREACHABLE_S
        listening = await _listen(served, port)
        answer = await served.ask(Ask(name="double", args={"n": 2}, timeout_s=5))
        assert answer.value == {"twice": 4}, answer
        assert server.serving
    await _hang_up(served, listening)


async def test_scripts_never_get_the_asks_address(sandbox: LocalSandbox) -> None:
    seen = await _call(sandbox, "scripts_see")
    assert json.loads(seen.text) == []


def test_the_ask_token_asks_and_does_nothing_else() -> None:
    served = host.Host({}, token="host")
    asking = {"authorization": f"Bearer {served.ask_token}"}
    assert served.reject("POST", Route.ASK, asking) is None
    for route in (Route.CALL, Route.ASKS, Route.ANSWER, Route.CANCEL, Route.SHUTDOWN):
        refused = served.reject("POST", route, asking)
        assert refused is not None and refused[0] == HTTPStatus.UNAUTHORIZED
