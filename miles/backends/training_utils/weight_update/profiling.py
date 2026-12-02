"""CPU wall timings for publication stages, without device synchronization."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import TypeVar

_Bucket = TypeVar("_Bucket")


@contextmanager
def publication_stage(metrics: dict[str, float] | None, name: str) -> Iterator[None]:
    if metrics is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        key = f"perf/weight_publication/{name}_time"
        metrics[key] = metrics.get(key, 0.0) + perf_counter() - start


def timed_buckets(buckets: Iterable[_Bucket], metrics: dict[str, float]) -> Iterator[_Bucket]:
    """Include iterator gathers/conversion, but exclude the consumer's send time."""
    iterator = iter(buckets)
    while True:
        with publication_stage(metrics, "prepare"):
            try:
                bucket = next(iterator)
            except StopIteration:
                return
        yield bucket
        # A consumed bucket can be several GiB. Do not pin it while next()
        # gathers/converts its successor; the consumer/protocol owns any
        # storage that still has an in-flight reader.
        del bucket
