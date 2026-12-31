"""Order r11 API teardown after successful drain, before socket cancellation."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from threading import local


def _cancel_if_idle(client, handler):
    # Inspect the processor and queue on their owning event loop. Leave any
    # pending requests, outputs and real engine errors to the native handler.
    if (
        not handler.done()
        and not client.get_num_unfinished_requests()
        and client.engine_core.outputs_queue.empty()
    ):
        handler.cancel()


def _finish_drained_reader(client, resources):
    if client is None or resources.engine_dead:
        return
    if getattr(client.engine_core, "resources", None) is not resources:
        return
    processes = getattr(resources.engine_manager, "processes", None)
    if not processes or any(proc.exitcode != 0 for proc in processes):
        return
    handler = client.output_handler
    if handler is None or handler.done():
        return
    loop = handler.get_loop()
    if loop.is_running():
        loop.call_soon_threadsafe(_cancel_if_idle, client, handler)


@contextmanager
def ordered_shutdown(llm_type, resources_type):
    """Scope the fix to the r11 CLI and the thread performing an explicit drain.

    r11 joins EngineCore before cleaning up BackgroundResources. Cancelling
    the socket task puts EngineDeadError on the output queue even on clean
    exit. Schedule reader cancellation first, without disrupting the drain.
    """
    draining = local()
    shutdown = llm_type.shutdown
    cleanup = resources_type.__call__

    @wraps(shutdown)
    def drain(client, timeout=None):
        if timeout is None or timeout <= 0:
            return shutdown(client, timeout=timeout)
        draining.client = client
        try:
            return shutdown(client, timeout=timeout)
        finally:
            del draining.client

    @wraps(cleanup)
    def release(resources):
        try:
            _finish_drained_reader(getattr(draining, "client", None), resources)
        finally:
            cleanup(resources)

    llm_type.shutdown = drain
    resources_type.__call__ = release
    try:
        yield
    finally:
        resources_type.__call__ = cleanup
        llm_type.shutdown = shutdown
