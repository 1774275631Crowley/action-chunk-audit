"""Bounded CPU-only input preparation; never owns or calls a GPU model."""
from collections import deque
from dataclasses import dataclass
import threading
import time


@dataclass
class PreparedCpuInput:
    index: int
    sample: dict
    batch: object
    payload_bytes: int
    timings: dict


class CpuInputReader:
    """A private dataset reader and processor, called by exactly one thread."""
    def __init__(self, dataset_root, metadata, split, processor_path):
        from native7_state_dataset import Native7StateIndex
        from transformers import AutoProcessor
        self.owner = threading.get_ident()
        self.metadata = metadata
        self.split = split
        self.dataset = Native7StateIndex(dataset_root, split)
        self.lookup = {row['episode_id']: i for i, row in enumerate(self.dataset.base.rows)}
        self.processor = AutoProcessor.from_pretrained(str(processor_path), local_files_only=True)

    def __call__(self, index):
        import numpy as np
        import torch
        from PIL import Image
        assert threading.get_ident() == self.owner
        meta = self.metadata[index]
        assert meta['split'] == self.split
        started = time.perf_counter()
        row = self.lookup[meta['episode_id']]
        sample = self.dataset[(self.dataset.base.ends[row-1] if row else 0) + meta['frame']]
        sample_ready = time.perf_counter()
        images = []
        try:
            for view in ('global', 'wrist'):
                with Image.open(sample['model_inputs']['images'][view]) as original:
                    images.append(original.convert('RGB'))
            images_ready = time.perf_counter()
            content = [{'type':'image'}, {'type':'text', 'text':sample['model_inputs']['instruction']}, {'type':'image'}]
            text = self.processor.apply_chat_template([{'role':'user', 'content':content}], tokenize=False, add_generation_prompt=True)
            batch = self.processor(text=text, images=images, return_tensors='pt', padding=False)
        finally:
            for image in images:
                image.close()
        assert all(not torch.is_tensor(value) or value.device.type == 'cpu' for value in batch.values())
        payload = sum(value.numel()*value.element_size() for value in batch.values() if torch.is_tensor(value))
        payload += sum(value.nbytes for value in sample['action_targets'].values() if isinstance(value, np.ndarray))
        payload += sample['current_state_raw'].nbytes + sample['model_inputs']['state_normalized'].nbytes
        return PreparedCpuInput(index, sample, batch, payload,
                dict(sample_seconds=sample_ready-started, image_decode_seconds=images_ready-sample_ready,
                     processor_seconds=time.perf_counter()-images_ready, total_seconds=time.perf_counter()-started))


class BoundedCpuPrefetch:
    """One producer, ordered consumption, a bounded queue, explicit shutdown.

    The factory runs inside the worker so its dataset cache and processor are
    private. Future samples are buffered on CPU; only the next requested sample
    is returned to the caller. A new instance is required at a split/reset.
    """
    def __init__(self, indices, reader_factory, max_samples=16, max_bytes=256*2**20):
        assert 1 <= max_samples <= 16 and 0 < max_bytes <= 256*2**20
        self.indices = tuple(indices)
        self.factory = reader_factory
        self.max_samples = max_samples
        self.max_bytes = max_bytes
        self.queue = deque()
        self.bytes = 0
        self.condition = threading.Condition()
        self.cancelled = False
        self.done = False
        self.error = None
        self.position = 0
        self.maximum_queued_samples = 0
        self.maximum_queued_bytes = 0
        self.maximum_sample_bytes = 0
        self.produced_samples = 0
        self.consumer_wait_seconds = 0.
        self.worker = threading.Thread(target=self._produce, name='native7-cpu-input', daemon=True)
        self.worker.start()

    def _produce(self):
        try:
            reader = self.factory()
            for index in self.indices:
                with self.condition:
                    if self.cancelled:
                        return
                value = reader(index)
                assert value.index == index and 0 <= value.payload_bytes <= self.max_bytes
                with self.condition:
                    self.maximum_sample_bytes = max(self.maximum_sample_bytes, value.payload_bytes)
                    while not self.cancelled and (len(self.queue) >= self.max_samples or self.bytes+value.payload_bytes > self.max_bytes):
                        self.condition.wait(.1)
                    if self.cancelled:
                        return
                    self.queue.append(value); self.bytes += value.payload_bytes
                    self.produced_samples += 1
                    self.maximum_queued_samples = max(self.maximum_queued_samples, len(self.queue))
                    self.maximum_queued_bytes = max(self.maximum_queued_bytes, self.bytes)
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()
        finally:
            with self.condition:
                self.done = True
                self.condition.notify_all()

    def next(self, timeout=120):
        started = time.monotonic()
        with self.condition:
            while not self.queue:
                if self.cancelled:
                    raise RuntimeError('CPU prefetch cancelled')
                if self.error is not None:
                    raise self.error
                if self.done:
                    raise StopIteration
                remaining = timeout-(time.monotonic()-started)
                if remaining <= 0:
                    raise TimeoutError('CPU input preparation timed out; no retry')
                self.condition.wait(min(.1, remaining))
            value = self.queue.popleft(); self.bytes -= value.payload_bytes
            assert value.index == self.indices[self.position], 'Prepared input order changed'
            self.position += 1
            self.consumer_wait_seconds += time.monotonic()-started
            self.condition.notify_all()
            return value

    def close(self, timeout=10):
        with self.condition:
            self.cancelled = True
            self.queue.clear(); self.bytes = 0
            self.condition.notify_all()
        self.worker.join(timeout)
        assert not self.worker.is_alive(), 'CPU worker did not stop in the bounded interval'

    def counters(self):
        with self.condition:
            return dict(queued_samples=len(self.queue), queued_bytes=self.bytes,
                maximum_queued_samples=self.maximum_queued_samples, maximum_queued_bytes=self.maximum_queued_bytes,
                maximum_sample_bytes=self.maximum_sample_bytes, produced_samples=self.produced_samples,
                consumed_samples=self.position, consumer_wait_seconds=self.consumer_wait_seconds,
                memory_bound_note='Queue bound plus at most one prepared producer item and one caller-held item; dataset/processor memory is separate')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
