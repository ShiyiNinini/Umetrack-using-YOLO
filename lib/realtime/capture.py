"""Low-latency capture wrapper that drops stale frames."""

from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Iterator


def replace_latest(queue: Queue, item) -> None:
    try:
        queue.put_nowait(item)
        return
    except Full:
        pass
    try:
        queue.get_nowait()
    except Empty:
        pass
    queue.put_nowait(item)


class _CaptureFailure:
    def __init__(self, error: BaseException) -> None:
        self.error = error


class LatestFrameCapture:
    """Read a capture source in the background and expose only its newest frame."""

    def __init__(self, source) -> None:
        self.source = source
        self._queue: Queue = Queue(maxsize=1)
        self._stop = Event()
        self._thread = Thread(target=self._capture_loop, daemon=True)
        self._started = False

    def _capture_loop(self) -> None:
        try:
            for frame in self.source.frames():
                if self._stop.is_set():
                    break
                replace_latest(self._queue, frame)
        except BaseException as error:  # Propagate device errors to the consumer.
            if not self._stop.is_set():
                replace_latest(self._queue, _CaptureFailure(error))

    def frames(self) -> Iterator:
        if not self._started:
            self._thread.start()
            self._started = True
        while not self._stop.is_set():
            item = self._queue.get()
            if isinstance(item, _CaptureFailure):
                raise item.error
            yield item

    def close(self) -> None:
        self._stop.set()
        self.source.close()
        if self._started:
            self._thread.join(timeout=2.0)
