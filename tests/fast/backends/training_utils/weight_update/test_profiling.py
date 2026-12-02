import weakref

import pytest

from miles.backends.training_utils.weight_update import profiling


def test_iterator_preparation_excludes_the_consumers_send_time(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(profiling, "perf_counter", lambda: clock[0])
    metrics = {}

    def source():
        clock[0] += 2
        yield ["first"]
        clock[0] += 3
        yield ["second"]
        clock[0] += 1

    buckets = []
    for bucket in profiling.timed_buckets(source(), metrics):
        buckets.append(bucket)
        clock[0] += 100  # receiver/transport work must not count as preparation
    assert buckets == [["first"], ["second"]]
    assert metrics == {"perf/weight_publication/prepare_time": 6}


def test_failed_publication_stage_records_time_and_preserves_the_error(monkeypatch):
    clock = iter([1.0, 4.0])
    monkeypatch.setattr(profiling, "perf_counter", lambda: next(clock))
    metrics = {}
    with pytest.raises(RuntimeError, match="receiver failed"):
        with profiling.publication_stage(metrics, "receiver_ack"):
            raise RuntimeError("receiver failed")
    assert metrics == {"perf/weight_publication/receiver_ack_time": 3}


def test_completed_bucket_is_not_retained_while_preparing_its_successor():
    """A timing wrapper must not keep a consumed multi-GiB GPU bucket alive."""

    class Bucket:
        pass

    class Source:
        previous = None
        remaining = 3

        def __iter__(self):
            return self

        def __next__(self):
            if self.previous is not None:
                assert self.previous() is None, "previous bucket retained during successor preparation"
            if not self.remaining:
                raise StopIteration
            self.remaining -= 1
            bucket = Bucket()
            self.previous = weakref.ref(bucket)
            return bucket

    consumed = []
    for bucket in profiling.timed_buckets(Source(), {}):
        consumed.append(weakref.ref(bucket))
        assert consumed[-1]() is not None
        del bucket  # The synchronous send/ACK consumer is finished with it.
    assert len(consumed) == 3
    assert all(reference() is None for reference in consumed)
