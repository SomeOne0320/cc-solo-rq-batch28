"""Tests for worker capabilities and the `required_capabilities` enqueue option.

These tests run against a real Redis server, including multi-process workers with
different capabilities sharing the same queue.
"""

from __future__ import annotations

import multiprocessing
import threading
import time
from datetime import datetime, timedelta, timezone

from redis import Redis

from rq import Queue, SimpleWorker, Worker
from rq.connections import get_connection_kwargs
from rq.exceptions import DequeueTimeout
from rq.job import Job, JobStatus
from rq.worker_registration import clean_worker_registry
from tests import RQTestCase
from tests.fixtures import div_by_zero, do_nothing, rpush, say_hello


def start_capability_worker(queue_name, conn_kwargs, worker_name, burst, capabilities=None):
    """Entry point for a worker running in a separate process."""
    w = Worker(
        [queue_name],
        name=worker_name,
        connection=Redis(**conn_kwargs),
        capabilities=capabilities,
    )
    w.work(burst=burst)


def start_capability_worker_process(queue_name, connection, worker_name, burst=True, capabilities=None):
    ForkProcess = multiprocessing.get_context('fork').Process

    p = ForkProcess(
        target=start_capability_worker,
        args=(queue_name, get_connection_kwargs(connection), worker_name, burst, capabilities),
    )
    p.start()
    return p


class TestJobRequiredCapabilities(RQTestCase):
    def test_default_is_none(self):
        """Jobs without required_capabilities behave exactly as before."""
        queue = Queue(connection=self.connection)
        job = queue.enqueue(say_hello)
        self.assertIsNone(job.required_capabilities)
        job.refresh()
        self.assertIsNone(job.required_capabilities)

    def test_create_job_stores_requirements(self):
        queue = Queue(connection=self.connection)
        job = queue.create_job(say_hello, required_capabilities=['printer'])
        self.assertEqual(job.required_capabilities, ['printer'])
        job.save()
        fetched = Job.fetch(job.id, connection=self.connection)
        self.assertEqual(fetched.required_capabilities, ['printer'])

    def test_multiple_requirements_all_persisted(self):
        queue = Queue(connection=self.connection)
        job = queue.enqueue(do_nothing, required_capabilities=['printer', 'pdf', 'scanner'])
        job.refresh()
        self.assertEqual(sorted(job.required_capabilities), ['pdf', 'printer', 'scanner'])

    def test_empty_requirements_means_none(self):
        """An empty declaration is equivalent to no requirements."""
        queue = Queue(connection=self.connection)
        job = queue.enqueue(say_hello, required_capabilities=[])
        job.refresh()
        self.assertIsNone(job.required_capabilities)

    def test_old_job_without_field_loads_as_none(self):
        """Job hashes written by older RQ versions lack the field."""
        queue = Queue(connection=self.connection)
        job = queue.enqueue(say_hello)
        self.connection.hdel(job.key, 'required_capabilities')
        fetched = Job.fetch(job.id, connection=self.connection)
        self.assertIsNone(fetched.required_capabilities)

    def test_enqueue_many_carries_requirements(self):
        queue = Queue(connection=self.connection)
        job_data = [
            queue.prepare_data(say_hello, required_capabilities=['printer']),
            queue.prepare_data(do_nothing),
        ]
        jobs = queue.enqueue_many(job_data)
        self.assertEqual(jobs[0].required_capabilities, ['printer'])
        self.assertIsNone(jobs[1].required_capabilities)
        jobs[0].refresh()
        jobs[1].refresh()
        self.assertEqual(jobs[0].required_capabilities, ['printer'])
        self.assertIsNone(jobs[1].required_capabilities)

    def test_enqueue_at_keeps_requirements(self):
        queue = Queue(connection=self.connection)
        when = datetime.now(timezone.utc) + timedelta(hours=1)
        job = queue.enqueue_at(when, do_nothing, required_capabilities=['printer'])
        job.refresh()
        self.assertEqual(job.required_capabilities, ['printer'])

    def test_dependent_job_keeps_requirements_when_promoted(self):
        """A deferred dependent's requirements survive the ready->queue promotion."""
        queue = Queue('dep-caps', connection=self.connection)
        parent = queue.enqueue(do_nothing)
        child = queue.enqueue(do_nothing, depends_on=parent, required_capabilities=['printer'])
        self.assertEqual(child.get_status(), JobStatus.DEFERRED)
        # Completing the parent promotes the child onto the queue.
        SimpleWorker([queue], connection=self.connection, name='dep-worker').work(burst=True)
        child.refresh()
        self.assertEqual(child.required_capabilities, ['printer'])
        self.assertEqual(child.get_status(), JobStatus.QUEUED)
        # A plain worker cannot take the promoted child...
        self.assertIsNone(
            Queue.dequeue_any([queue], timeout=None, connection=self.connection, capabilities=frozenset())
        )
        # ...but a capable worker can.
        job, _ = Queue.dequeue_any(
            [queue], timeout=None, connection=self.connection, capabilities=frozenset({'printer'})
        )
        self.assertEqual(job.id, child.id)


class TestCapabilityDequeue(RQTestCase):
    def _enqueue_mixed_batch(self, queue):
        """Plain, printer-only, printer+pdf, plain — returns the jobs in queue order."""
        j1 = queue.enqueue(do_nothing)  # any worker
        j2 = queue.enqueue(do_nothing, required_capabilities=['printer'])
        j3 = queue.enqueue(do_nothing, required_capabilities=['printer', 'pdf'])
        j4 = queue.enqueue(say_hello, 'plain')  # any worker, behind the restricted ones
        return j1, j2, j3, j4

    def test_legacy_dequeue_ignores_capabilities_argument_when_none(self):
        """capabilities=None keeps the legacy head-pop behavior."""
        queue = Queue(connection=self.connection)
        j1, j2, j3, j4 = self._enqueue_mixed_batch(queue)
        job, _ = Queue.dequeue_any([queue], timeout=None, connection=self.connection)
        self.assertEqual(job.id, j1.id)
        job, _ = Queue.dequeue_any([queue], timeout=None, connection=self.connection)
        self.assertEqual(job.id, j2.id)

    def test_worker_without_capabilities_skips_restricted_jobs(self):
        queue = Queue(connection=self.connection)
        j1, j2, j3, j4 = self._enqueue_mixed_batch(queue)

        job, _ = Queue.dequeue_any([queue], timeout=None, connection=self.connection, capabilities=frozenset())
        self.assertEqual(job.id, j1.id)
        # j2 (printer) at the head must be skipped in favor of j4 further back.
        job, _ = Queue.dequeue_any([queue], timeout=None, connection=self.connection, capabilities=frozenset())
        self.assertEqual(job.id, j4.id)
        # Only the restricted jobs remain, in their original order.
        self.assertEqual(queue.job_ids, [j2.id, j3.id])

    def test_skipped_jobs_keep_position_status_and_id(self):
        queue = Queue(connection=self.connection)
        j1, j2, j3, j4 = self._enqueue_mixed_batch(queue)
        original_ids = queue.job_ids

        Queue.dequeue_any([queue], timeout=None, connection=self.connection, capabilities=frozenset())
        Queue.dequeue_any([queue], timeout=None, connection=self.connection, capabilities=frozenset())

        self.assertEqual(queue.job_ids, [j2.id, j3.id])
        self.assertEqual(original_ids[1], j2.id)
        self.assertEqual(original_ids[2], j3.id)
        self.assertEqual(j2.get_status(), JobStatus.QUEUED)
        self.assertEqual(j3.get_status(), JobStatus.QUEUED)

    def test_partial_capabilities_match(self):
        """A worker advertising only `printer` must not take a printer+pdf job."""
        queue = Queue(connection=self.connection)
        j1, j2, j3, j4 = self._enqueue_mixed_batch(queue)

        job, _ = Queue.dequeue_any(
            [queue], timeout=None, connection=self.connection, capabilities=frozenset({'printer'})
        )
        self.assertEqual(job.id, j1.id)
        job, _ = Queue.dequeue_any(
            [queue], timeout=None, connection=self.connection, capabilities=frozenset({'printer'})
        )
        self.assertEqual(job.id, j2.id)
        job, _ = Queue.dequeue_any(
            [queue], timeout=None, connection=self.connection, capabilities=frozenset({'printer'})
        )
        # j3 needs pdf too, so j4 is taken instead.
        self.assertEqual(job.id, j4.id)
        self.assertIsNone(
            Queue.dequeue_any([queue], timeout=None, connection=self.connection, capabilities=frozenset({'printer'}))
        )
        self.assertEqual(queue.job_ids, [j3.id])

    def test_full_capabilities_match(self):
        queue = Queue(connection=self.connection)
        j1, j2, j3, j4 = self._enqueue_mixed_batch(queue)
        caps = frozenset({'printer', 'pdf'})
        taken = []
        for _ in range(4):
            result = Queue.dequeue_any([queue], timeout=None, connection=self.connection, capabilities=caps)
            taken.append(result[0].id)
        # Eligible jobs are still handed out in original FIFO order.
        self.assertEqual(taken, [j1.id, j2.id, j3.id, j4.id])
        self.assertEqual(queue.count, 0)

    def test_blocking_dequeue_times_out_like_empty_queue(self):
        queue = Queue(connection=self.connection)
        j = queue.enqueue(do_nothing, required_capabilities=['printer'])
        start = time.monotonic()
        with self.assertRaises(DequeueTimeout):
            Queue.dequeue_any([queue], timeout=1, connection=self.connection, capabilities=frozenset())
        self.assertGreaterEqual(time.monotonic() - start, 0.9)
        # Nothing was moved or requeued: same head, clean intermediate queue.
        self.assertEqual(queue.job_ids, [j.id])
        self.assertEqual(self.connection.lrange(queue.intermediate_queue_key, 0, -1), [])
        self.assertEqual(j.get_status(), JobStatus.QUEUED)

    def test_blocking_dequeue_waits_then_takes_eligible_later_job(self):
        """An ineligible head must not make a blocking worker miss a later eligible job."""
        queue = Queue(connection=self.connection)
        head = queue.enqueue(do_nothing, required_capabilities=['printer'])

        result = {}

        def block_and_dequeue():
            try:
                result['job'] = Queue.dequeue_any(
                    [queue],
                    timeout=5,
                    connection=Redis(**get_connection_kwargs(self.connection)),
                    capabilities=frozenset(),
                )
            except DequeueTimeout:
                result['job'] = None

        thread = threading.Thread(target=block_and_dequeue)
        thread.start()
        time.sleep(0.5)
        later = queue.enqueue(say_hello, 'later')
        thread.join(8)

        self.assertIsNotNone(result['job'])
        self.assertEqual(result['job'][0].id, later.id)
        # The ineligible head is still waiting at the same position.
        self.assertEqual(queue.job_ids, [head.id])
        self.assertEqual(self.connection.lrange(queue.intermediate_queue_key, 0, -1), [])

    def test_multi_queue_skips_ineligible_head(self):
        """BLPOP path (multiple queues): later queues keep moving."""
        q1 = Queue('caps-mq1', connection=self.connection)
        q2 = Queue('caps-mq2', connection=self.connection)
        restricted = q1.enqueue(do_nothing, required_capabilities=['printer'])
        eligible = q2.enqueue(say_hello, 'ok')

        job, queue = Queue.dequeue_any([q1, q2], timeout=None, connection=self.connection, capabilities=frozenset())
        self.assertEqual(job.id, eligible.id)
        self.assertEqual(queue.name, q2.name)
        self.assertEqual(q1.job_ids, [restricted.id])
        self.assertEqual(restricted.get_status(), JobStatus.QUEUED)

    def test_missing_job_hash_is_skipped(self):
        """A queue entry whose job hash vanished is dropped like the legacy path."""
        queue = Queue(connection=self.connection)
        stale_id = 'stale-job'
        self.connection.rpush(queue.key, stale_id)
        live = queue.enqueue(say_hello)
        job, _ = Queue.dequeue_any([queue], timeout=None, connection=self.connection, capabilities=frozenset())
        self.assertEqual(job.id, live.id)
        self.assertNotIn(stale_id, queue.job_ids)

    def test_eligible_head_taken_from_large_queue_in_fifo_order(self):
        """Many plain jobs behind a restricted head keep normal FIFO semantics."""
        queue = Queue('large-caps', connection=self.connection)
        blocked = queue.enqueue(do_nothing, required_capabilities=['printer'])
        plain_jobs = [queue.enqueue(say_hello, i) for i in range(25)]

        taken = []
        for _ in range(len(plain_jobs)):
            job, _ = Queue.dequeue_any([queue], timeout=None, connection=self.connection, capabilities=frozenset())
            taken.append(job.id)
        self.assertEqual(taken, [job.id for job in plain_jobs])
        # The restricted head never moved.
        self.assertEqual(queue.job_ids, [blocked.id])

    def test_capable_worker_drains_large_mixed_queue(self):
        """A fully capable worker drains everything in enqueue order."""
        queue = Queue('drain-caps', connection=self.connection)
        jobs = []
        for i in range(15):
            if i % 3 == 0:
                jobs.append(queue.enqueue(do_nothing, required_capabilities=['printer']))
            else:
                jobs.append(queue.enqueue(say_hello, i))
        caps = frozenset({'printer'})
        taken = []
        while True:
            result = Queue.dequeue_any([queue], timeout=None, connection=self.connection, capabilities=caps)
            if result is None:
                break
            taken.append(result[0].id)
        self.assertEqual(taken, [job.id for job in jobs])
        self.assertEqual(queue.count, 0)


class TestWorkerCapabilities(RQTestCase):
    def test_worker_defaults_to_no_capabilities(self):
        queue = Queue(connection=self.connection)
        worker = SimpleWorker([queue], connection=self.connection)
        self.assertEqual(worker.capabilities, frozenset())

    def test_worker_and_simple_worker_accept_capabilities(self):
        queue = Queue(connection=self.connection)
        worker = Worker([queue], connection=self.connection, capabilities=['printer', 'pdf'])
        simple = SimpleWorker([queue], connection=self.connection, capabilities=('printer',))
        self.assertEqual(worker.capabilities, frozenset({'printer', 'pdf'}))
        self.assertEqual(simple.capabilities, frozenset({'printer'}))

    def test_simple_worker_skips_ineligible_jobs(self):
        queue = Queue('sw-caps', connection=self.connection)
        plain = queue.enqueue(say_hello, 'plain')
        printer_job = queue.enqueue(do_nothing, required_capabilities=['printer'])
        behind = queue.enqueue(say_hello, 'behind')

        worker = SimpleWorker([queue], connection=self.connection, name='plain-simple')
        self.assertTrue(worker.work(burst=True))

        self.assertEqual(plain.get_status(), JobStatus.FINISHED)
        self.assertEqual(behind.get_status(), JobStatus.FINISHED)
        self.assertEqual(printer_job.get_status(), JobStatus.QUEUED)
        self.assertEqual(queue.job_ids, [printer_job.id])

        # A capable worker then processes the waiting job without reordering.
        capable = SimpleWorker([queue], connection=self.connection, name='printer-simple', capabilities=['printer'])
        self.assertTrue(capable.work(burst=True))
        self.assertEqual(queue.count, 0)
        self.assertEqual(printer_job.get_status(), JobStatus.FINISHED)

    def test_fork_worker_skips_ineligible_jobs(self):
        queue = Queue('w-caps', connection=self.connection)
        plain = queue.enqueue(say_hello, 'plain')
        printer_job = queue.enqueue(do_nothing, required_capabilities=['printer'])

        worker = Worker([queue], connection=self.connection, name='plain-fork')
        self.assertTrue(worker.work(burst=True))

        self.assertEqual(plain.get_status(), JobStatus.FINISHED)
        self.assertEqual(printer_job.get_status(), JobStatus.QUEUED)

        capable = Worker([queue], connection=self.connection, name='printer-fork', capabilities=['printer'])
        self.assertTrue(capable.work(burst=True))
        self.assertEqual(printer_job.get_status(), JobStatus.FINISHED)

    def test_worker_persists_capabilities_in_registration(self):
        """Capabilities are recorded in the worker hash and restored on refresh."""
        queue = Queue(connection=self.connection)
        worker = Worker([queue], connection=self.connection, name='caps-registration', capabilities=['printer', 'pdf'])
        worker.register_birth()
        try:
            raw = self.connection.hget(worker.key, 'capabilities')
            self.assertIsNotNone(raw)
            import json

            self.assertEqual(sorted(json.loads(raw)), ['pdf', 'printer'])

            restored = Worker.find_by_key(worker.key, connection=self.connection)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.capabilities, frozenset({'printer', 'pdf'}))
        finally:
            worker.register_death()
            clean_worker_registry(queue)

    def test_retry_still_works_for_eligible_worker(self):
        """Retries and failure bookkeeping are unchanged for capability jobs."""
        from rq import Retry

        queue = Queue('retry-caps', connection=self.connection)
        job = queue.enqueue(
            div_by_zero,
            4,
            required_capabilities=['printer'],
            retry=Retry(max=1, interval=0),
        )
        worker = SimpleWorker([queue], connection=self.connection, name='retry-printer', capabilities=['printer'])
        worker.work(burst=True)
        job.refresh()
        self.assertEqual(job.get_status(), JobStatus.FAILED)
        # One retry was consumed and the failure was registered.
        self.assertEqual(job.retries_left, 0)
        self.assertIn(job.id, queue.failed_job_registry.get_job_ids())

    def test_real_redis_mixed_workers_same_queue(self):
        """Two processes with different capabilities share one queue.

        Plain reports keep flowing while print requests wait in place until a
        worker advertising the printer capability processes them; every job is
        executed exactly once.
        """
        queue = Queue('shared-caps', connection=self.connection)
        record_key = 'shared-caps:record'
        conn_kwargs = get_connection_kwargs(self.connection)

        # Alternate plain and printer jobs, starting with a printer job so the
        # plain worker immediately hits the skip path on its first dequeue.
        jobs = []
        for i in range(6):
            if i % 2 == 0:
                job = queue.enqueue(
                    rpush,
                    record_key,
                    f'print-{i}',
                    conn_kwargs,
                    append_worker_name=True,
                    required_capabilities=['printer'],
                )
            else:
                job = queue.enqueue(
                    rpush,
                    record_key,
                    f'plain-{i}',
                    conn_kwargs,
                    append_worker_name=True,
                )
            jobs.append(job)

        plain_worker = start_capability_worker_process(
            queue.name, self.connection, worker_name='plain-proc', burst=True
        )
        printer_worker = start_capability_worker_process(
            queue.name,
            self.connection,
            worker_name='printer-proc',
            burst=True,
            capabilities=['printer'],
        )

        plain_worker.join(timeout=30)
        printer_worker.join(timeout=30)
        self.assertFalse(plain_worker.is_alive())
        self.assertFalse(printer_worker.is_alive())
        self.assertEqual(plain_worker.exitcode, 0)
        self.assertEqual(printer_worker.exitcode, 0)

        # Everything was processed; nothing lingered in the queue or intermediate queue.
        self.assertEqual(queue.count, 0)
        self.assertEqual(self.connection.llen(queue.intermediate_queue_key), 0)

        records = [entry.decode() for entry in self.connection.lrange(record_key, 0, -1)]
        self.assertEqual(len(records), 6)
        # Each job produced exactly one record.
        labels = {record.split(':')[0] for record in records}
        self.assertEqual(labels, {f'print-{i}' if i % 2 == 0 else f'plain-{i}' for i in range(6)})

        by_worker: dict[str, list[str]] = {}
        for record in records:
            label, worker_name = record.rsplit(':', 1)
            by_worker.setdefault(worker_name, []).append(label)

        # Printer jobs only ran on the capable worker; the plain worker only
        # ever touched jobs without requirements.
        self.assertTrue(all(label.startswith('print-') for label in by_worker['printer-proc']))
        self.assertTrue(all(label.startswith('plain-') for label in by_worker['plain-proc']))
        self.assertEqual(len(by_worker['printer-proc']), 3)
        self.assertEqual(len(by_worker['plain-proc']), 3)

        for job in jobs:
            self.assertEqual(job.get_status(), JobStatus.FINISHED)

    def test_real_redis_concurrent_capable_workers_execute_each_job_once(self):
        """Under concurrency Redis guarantees a job is handed to one worker only."""
        queue = Queue('race-caps', connection=self.connection)
        record_key = 'race-caps:record'
        num_jobs = 20
        conn_kwargs = get_connection_kwargs(self.connection)

        for i in range(num_jobs):
            queue.enqueue(
                rpush,
                record_key,
                f'job-{i}',
                conn_kwargs,
                required_capabilities=['printer'],
            )

        workers = [
            start_capability_worker_process(
                queue.name,
                self.connection,
                worker_name=f'printer-{i}',
                burst=True,
                capabilities=['printer'],
            )
            for i in range(4)
        ]
        for worker in workers:
            worker.join(timeout=60)
            self.assertFalse(worker.is_alive())
            self.assertEqual(worker.exitcode, 0)

        records = [entry.decode() for entry in self.connection.lrange(record_key, 0, -1)]
        self.assertEqual(len(records), num_jobs)
        self.assertEqual(len(set(records)), num_jobs)
        self.assertEqual(queue.count, 0)
