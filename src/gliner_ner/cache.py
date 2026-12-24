from collections import OrderedDict
from collections.abc import Hashable
from threading import Lock

_MISS = object()


class LRUCache:
    """Bounded in-process LRU cache safe to share across worker threads."""

    def __init__(self, maxsize: int):
        self.maxsize = max(0, maxsize)
        self._data: OrderedDict[Hashable, object] = OrderedDict()
        self._lock = Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: Hashable) -> object:
        if self.maxsize == 0:
            return _MISS
        with self._lock:
            if key not in self._data:
                self._misses += 1
                return _MISS
            self._data.move_to_end(key)
            self._hits += 1
            return self._data[key]

    def set(self, key: Hashable, value: object) -> None:
        if self.maxsize == 0:
            return
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._data),
                "max_size": self.maxsize,
                "hits": self._hits,
                "misses": self._misses,
            }


def is_miss(value: object) -> bool:
    return value is _MISS
