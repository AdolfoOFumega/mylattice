"""
Background work of the GUI: computations run in a worker thread so that the page stays responsive, and their
results are applied to the plots on the event loop of the page (the same code works in the server and in Jupyter).
"""
import asyncio
import threading
import time
import traceback

import panel as pn


def on_document(doc, fn, *args):
    """Run fn(*args) where it may change the plots: on the next tick of the Bokeh document (with its lock), or
    directly when there is no document (notebook preview, tests)."""
    if doc is None:
        fn(*args)
        return
    try:
        doc.add_next_tick_callback(lambda: fn(*args))
    except (AttributeError, RuntimeError, ValueError):
        pass                                                # the page was closed meanwhile


def schedule(coroutine_function):
    """Run an async function on the event loop of the current page."""
    if pn.state.curdoc is not None or pn.state._is_pyodide:
        pn.state.execute(coroutine_function)
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None:
        loop.create_task(coroutine_function())
    else:
        asyncio.run(coroutine_function())


class LatestOnly:
    """
    Run `compute(*args)` in a thread for the newest request only: while one computation runs, newer requests
    replace each other, and only the last one is computed next (so that a dragged slider never queues up work).
    `apply(result)` is called on the event loop with every result; errors go to `on_error(exception)`.
    """

    def __init__(self, compute, apply, on_error=None):
        self.compute = compute
        self.apply = apply
        self.on_error = on_error
        self._pending = None
        self._running = False
        self.computed = 0

    def submit(self, *args):
        self._pending = args
        if not self._running:
            self._running = True
            self._doc = pn.state.curdoc
            schedule(self._run)

    async def _run(self):
        doc = getattr(self, "_doc", None)
        try:
            while self._pending is not None:
                args, self._pending = self._pending, None
                try:
                    result = await asyncio.to_thread(self.compute, *args)
                except Exception as err:                    # shown to the user, the loop goes on
                    if self.on_error:
                        on_document(doc, self.on_error, err)
                    continue
                self.computed += 1
                on_document(doc, self.apply, result)
        finally:
            self._running = False

    def run_now(self, *args):
        """Compute and apply synchronously (tests, first render)."""
        result = self.compute(*args)
        self.apply(result)
        self.computed += 1
        return result


class Task:
    """
    A long computation (inference, refinement) in a worker thread, with a progress bar, a status line and a cancel
    event. fn(progress, cancel) gets progress(fraction, message) and a threading.Event.
    """

    def __init__(self, progress_bar, status, buttons=()):
        self.bar = progress_bar
        self.status = status
        self.buttons = list(buttons)
        self.cancel = threading.Event()
        self._state = (0.0, "")
        self._callback = None
        self.running = False

    def _progress(self, fraction, message):
        self._state = (fraction, message)

    def _poll(self):
        fraction, message = self._state
        self.bar.value = int(round(100 * fraction))
        self.status.object = message

    def start(self, fn, on_done, on_error=None, on_cancel=None, label="working"):
        if self.running:
            return
        self.running = True
        self.cancel = threading.Event()
        self._state = (0.0, label)
        for b in self.buttons:
            b.disabled = True
        self.bar.visible = True
        self._poll()
        doc = pn.state.curdoc
        if doc is not None:
            self._callback = pn.state.add_periodic_callback(self._poll, period=250)
        t0 = time.time()

        def finish(kind, value):
            self.running = False
            if self._callback is not None:
                self._callback.stop()
                self._callback = None
            for b in self.buttons:
                b.disabled = False
            self.bar.visible = False
            if kind == "done":
                self._state = (1.0, f"done in {time.time() - t0:.1f} s")
                self._poll()
                on_done(value)
            elif kind == "cancelled":
                self.status.object = "cancelled"
                if on_cancel:
                    on_cancel()
            else:
                self.status.object = f"**error:** {value}"
                if on_error:
                    on_error(value)

        async def runner():
            from ..ml.api import Cancelled
            try:
                result = await asyncio.to_thread(fn, self._progress, self.cancel)
            except Cancelled:
                on_document(doc, finish, "cancelled", None)
            except Exception as err:
                traceback.print_exc()
                on_document(doc, finish, "error", err)
            else:
                on_document(doc, finish, "done", result)

        schedule(runner)

    def stop(self):
        self.cancel.set()
