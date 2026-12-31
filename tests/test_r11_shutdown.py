"""Exercise the r11 shutdown ordering without requiring a model or accelerator."""

import asyncio
from types import SimpleNamespace

import pytest

from vllm_hust_vspec.r11.shutdown import ordered_shutdown


@pytest.mark.parametrize(
    ("timeout", "exitcode", "pending", "dead", "queued", "cancel_reader"),
    [
        (60, 0, 0, False, False, True),
        (60, None, 0, False, False, False),
        (60, 1, 0, False, False, False),
        (60, 0, 1, False, False, False),
        (60, 0, 0, True, False, False),
        (60, 0, 0, False, True, False),
        (0, 0, 0, False, False, False),
        (None, 0, 0, False, False, False),
    ],
)
def test_drain_disarms_only_an_idle_reader(timeout, exitcode, pending, dead, queued, cancel_reader):
    async def exercise():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        reader = asyncio.create_task(queue.get())
        await asyncio.sleep(0)
        engine_error = RuntimeError("engine failed")
        cancelled_socket = RuntimeError("socket cancelled")
        process = SimpleNamespace(exitcode=None)

        class Resources:
            engine_manager = SimpleNamespace(processes=[process])
            engine_dead = dead

            def __call__(self):
                # The socket task is cancelled from the cleanup thread. Its
                # cancellation handler wakes the reader with a terminal error.
                loop.call_soon_threadsafe(queue.put_nowait, cancelled_socket)

        resources = Resources()

        class Client:
            output_handler = reader
            engine_core = SimpleNamespace(resources=resources, outputs_queue=queue)

            def get_num_unfinished_requests(self):
                assert asyncio.get_running_loop() is loop
                return pending

            def shutdown(self, timeout=None):
                assert not reader.done()
                process.exitcode = exitcode
                if queued:
                    loop.call_soon_threadsafe(queue.put_nowait, engine_error)
                resources()

        original = Client.shutdown, Resources.__call__
        with ordered_shutdown(Client, Resources):
            await asyncio.to_thread(Client().shutdown, timeout=timeout)
            if cancel_reader:
                with pytest.raises(asyncio.CancelledError):
                    await reader
                assert queue.get_nowait() is cancelled_socket
            else:
                assert await reader is (engine_error if queued else cancelled_socket)
        assert original == (Client.shutdown, Resources.__call__)

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


def test_cleanup_still_runs_on_failed_shutdown():
    class Resources:
        engine_dead = True
        closed = False

        def __call__(self):
            self.closed = True

    resources = Resources()

    class Client:
        def shutdown(self, timeout=None):
            resources()
            raise RuntimeError("drain failed")

    original = Client.shutdown, Resources.__call__
    with pytest.raises(RuntimeError, match="drain failed"), ordered_shutdown(Client, Resources):
        Client().shutdown(timeout=60)
    assert resources.closed
    assert original == (Client.shutdown, Resources.__call__)
