import json, dataclasses, pytest
from cloud.replay.object_store import LocalObjectStore
from cloud.replay.replay_index import ReplayIndex
from cloud.ingestion.local_event_bus import LocalEventBus
from cloud.ingestion.episode_validator import EpisodeValidator
from cloud.ingestion.metadata_indexer import MetadataIndexer
from cloud.ingestion.event_consumer import EventConsumer

@pytest.mark.asyncio
async def test_ingestion_pipeline_end_to_end(tmp_path):
    """Publish mock event → consumer processes → replay index updated."""
    from tests.unit.test_ingestion import _make_ready_event
    import dataclasses

    store = LocalObjectStore(str(tmp_path / "store"))
    index = ReplayIndex()
    bus = LocalEventBus()
    validator = EpisodeValidator(store)
    indexer = MetadataIndexer(store, index)
    consumer = EventConsumer(bus, validator, indexer)
    await consumer.start()

    ready_event = _make_ready_event(store, episode_id="ep-42", task_id="task_a", num_frames=15)
    await bus.publish("episode.ready", dataclasses.asdict(ready_event))

    assert consumer.validated_count == 1
    assert consumer.rejected_count == 0
    assert index.total_frames("task_a") == 15
