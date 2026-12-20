"""
Tests for BatchQueue request batching.

The queue is tested with a fake model manager, so no model or GPU is needed.
"""

import asyncio

import pytest

from app.model_manager import BatchQueue, InvalidSequenceError
from app.schemas import BatchPredictionResponse, GPUDistributionInfo, SequenceResult

# Seconds a test waits for a request before it counts as hung
HANG_TIMEOUT = 2.0


class FakeModelManager:
    """Stands in for ModelManager and answers every sequence with a tiny embedding."""

    model_name = "fake-esm2"

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls: list[list[str]] = []
        self.error: Exception | None = None
        self.drop_last_result = False

    async def predict_batch(
        self,
        sequences: list[str],
        include_embeddings: bool = True,
        include_attention: bool = False,
    ) -> BatchPredictionResponse:
        self.calls.append(list(sequences))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error

        results = [
            SequenceResult(
                sequence=seq,
                sequence_length=len(seq),
                embedding=[0.1, 0.2],
                embedding_dim=2,
                gpu_id=0,
            )
            for seq in sequences
        ]
        if self.drop_last_result:
            results = results[:-1]

        return BatchPredictionResponse(
            results=results,
            total_sequences=len(results),
            total_inference_time_ms=1.0,
            average_time_per_sequence_ms=1.0,
            distribution_info=GPUDistributionInfo(
                total_sequences=len(results),
                num_gpus_used=1,
                sequences_per_gpu={"gpu_0": len(results)},
                gpu_assignments={"gpu_0": list(range(len(results)))},
            ),
            model_name=self.model_name,
        )


@pytest.fixture
async def make_queue():
    """Build running BatchQueues around a fake manager and stop them afterwards."""
    queues = []

    async def make(manager=None, max_wait_ms=20):
        manager = manager or FakeModelManager()
        queue = BatchQueue(manager, max_wait_ms=max_wait_ms)
        await queue.start()
        queues.append(queue)
        return queue, manager

    yield make

    for queue in queues:
        await queue.stop()


class TestBatching:
    """Requests that arrive together are processed together."""

    async def test_concurrent_requests_share_one_batch(self, make_queue):
        queue, manager = await make_queue(max_wait_ms=50)
        sequences = ["MKTV", "ACDE", "GGGG"]

        results = await asyncio.wait_for(
            asyncio.gather(*(queue.predict(seq) for seq in sequences)), HANG_TIMEOUT
        )

        assert [r.sequence for r in results] == sequences
        assert manager.calls == [sequences]

    async def test_model_error_reaches_every_request_in_the_batch(self, make_queue):
        manager = FakeModelManager()
        manager.error = RuntimeError("model exploded")
        queue, _ = await make_queue(manager, max_wait_ms=50)

        results = await asyncio.wait_for(
            asyncio.gather(
                queue.predict("MKTV"), queue.predict("ACDE"), return_exceptions=True
            ),
            HANG_TIMEOUT,
        )

        assert all(isinstance(r, RuntimeError) for r in results)
        assert all("model exploded" in str(r) for r in results)


class TestBadInput:
    """One bad request must not affect the requests batched with it."""

    async def test_invalid_sequence_does_not_fail_other_requests(self, make_queue):
        queue, manager = await make_queue(max_wait_ms=50)

        good = asyncio.create_task(queue.predict("MKTV"))
        with pytest.raises(InvalidSequenceError):
            await queue.predict("MKT!!")

        result = await asyncio.wait_for(good, HANG_TIMEOUT)
        assert result.sequence == "MKTV"
        assert manager.calls == [["MKTV"]]

    async def test_cancelled_request_is_skipped_while_queued(self, make_queue):
        queue, manager = await make_queue(max_wait_ms=200)

        first = asyncio.create_task(queue.predict("AAAA"))
        second = asyncio.create_task(queue.predict("CCCC"))
        await asyncio.sleep(0.02)  # both are queued and the batch is still filling
        first.cancel()

        result = await asyncio.wait_for(second, HANG_TIMEOUT)
        assert result.sequence == "CCCC"
        assert manager.calls == [["CCCC"]]

    async def test_request_cancelled_during_inference_does_not_fail_others(
        self, make_queue
    ):
        manager = FakeModelManager(delay=0.15)
        queue, _ = await make_queue(manager, max_wait_ms=10)

        first = asyncio.create_task(queue.predict("AAAA"))
        second = asyncio.create_task(queue.predict("CCCC"))
        await asyncio.sleep(0.07)  # the batch is now inside the model call
        first.cancel()

        result = await asyncio.wait_for(second, HANG_TIMEOUT)
        assert result.sequence == "CCCC"


class TestNoHangs:
    """Every accepted request ends with a result or an error, never a wait forever."""

    async def test_missing_results_fail_requests_instead_of_hanging(self, make_queue):
        manager = FakeModelManager()
        manager.drop_last_result = True
        queue, _ = await make_queue(manager, max_wait_ms=50)

        results = await asyncio.wait_for(
            asyncio.gather(
                queue.predict("MKTV"), queue.predict("ACDE"), return_exceptions=True
            ),
            HANG_TIMEOUT,
        )

        assert all(isinstance(r, RuntimeError) for r in results)

    async def test_stop_during_a_batch_still_answers_the_request(self, make_queue):
        manager = FakeModelManager(delay=0.2)
        queue, _ = await make_queue(manager, max_wait_ms=10)

        request = asyncio.create_task(queue.predict("AAAA"))
        await asyncio.sleep(0.1)  # the batch is now inside the model call
        await queue.stop()

        result = await asyncio.wait_for(request, HANG_TIMEOUT)
        assert result.sequence == "AAAA"

    async def test_predict_raises_before_the_queue_is_started(self):
        queue = BatchQueue(FakeModelManager())

        with pytest.raises(RuntimeError, match="not running"):
            await asyncio.wait_for(queue.predict("MKTV"), HANG_TIMEOUT)

    async def test_predict_raises_after_the_queue_is_stopped(self, make_queue):
        queue, _ = await make_queue()
        await queue.stop()

        with pytest.raises(RuntimeError, match="not running"):
            await asyncio.wait_for(queue.predict("MKTV"), HANG_TIMEOUT)
