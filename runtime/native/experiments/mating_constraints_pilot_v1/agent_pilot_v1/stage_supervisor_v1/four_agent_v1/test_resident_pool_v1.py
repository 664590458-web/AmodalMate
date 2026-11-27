import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from common import HERE, digest, object_hash, read, save
import resident_generation_v1 as original
import resident_pool_v1 as pool
import resident_pool_queue_v1 as queue
import resident_pool_worker_v1 as worker
from resident_protocol_v1 import request
from serial_resident_v1 import FILES as LEGACY_FILES
from unattended_execution_v1 import process_identity


class FakeEngine:
    def __init__(self):
        self.loads, self.jobs = 1, 0
        self.pool_audit_active = False

    def generate(self, settings, root):
        self.jobs += 1
        result = dict(completed=True, synthetic_cpu=True, jobs=self.jobs)
        save(root / 'worker_result.json', result)
        return result


class PoolFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='cpu_shared_pool_', dir=HERE / 'cache')
        sockets = tempfile.TemporaryDirectory(prefix='cvpr-pool-test-')
        self.addCleanup(temporary.cleanup)
        self.addCleanup(sockets.cleanup)
        self.root = Path(temporary.name)
        self.pool = self.root / 'pool'
        self.endpoints = {role: str(Path(sockets.name) / (role + '.sock')) for role in ('mm', 'trellis')}
        self.devices = dict(mm='synthetic_cpu_mm', trellis='synthetic_cpu_trellis')
        self.binding = dict(version=pool.POLICY, sources={}, generation_source_sha256='synthetic_cpu')
        for target, name, value in [(pool, 'HERE', self.root), (pool, 'POOL', self.pool),
                (original, 'HERE', self.root)]:
            context = patch.object(target, name, value)
            context.start()
            self.addCleanup(context.stop)
        for name, replacement in [('binding', Mock(return_value=self.binding)),
                ('verified_plan', Mock(side_effect=lambda batch: read(batch / 'plan.json')))]:
            context = patch.object(pool, name, replacement)
            context.start()
            self.addCleanup(context.stop)
        for filename in LEGACY_FILES:
            path = self.root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('SYNTHETIC_CPU_FIXTURE = True\n')
        save(self.pool / 'identity.json', dict(pool_id='test_pool', root=str(self.root), binding=self.binding))
        self.host = dict(status='ready', pool_id='test_pool', process=process_identity(os.getpid()),
            services={role: process_identity(os.getpid()) for role in self.endpoints},
            endpoints=self.endpoints, devices=self.devices)
        save(self.pool / 'host.json', self.host)
        for role in self.endpoints:
            save(self.pool / 'services' / role / 'status.json', self.healthy(role))
        self.first = self.batch('first_v1')
        self.second = self.batch('second_v1')

    def healthy(self, role):
        return dict(status='ready', jobs=0, model_loads=1, pid=os.getpid(),
            process=process_identity(os.getpid()), pool_id='test_pool', role=role)

    def respond(self, endpoint, payload, timeout):
        return self.healthy('mm' if endpoint.endswith('mm.sock') else 'trellis')

    def batch(self, name):
        batch = self.root / 'batches' / name
        save(batch / 'plan.json', dict(user_statement='Synthetic CPU test only',
            cases=[dict(run_name=name)], execution=dict(service_wait_seconds=1)))
        save(batch / 'queue.json', dict(status='prepared', cases=[dict(run_name=name, status='pending')]))
        return batch

    def prepare_job(self, batch, role='mm', directory=None):
        directory = directory or self.root / 'runs' / batch.name
        if not (directory / 'spec.json').exists():
            save(directory / 'spec.json', dict(case_id=batch.name, generation_authorized=True))
            save(directory / 'state.json', dict(status='active', attempts=[], transactions=[]))
            save(directory / 'release.json', dict(files={}))
            pool.bind_run(directory, batch, self.endpoints, self.devices)
        name = role + '_000'
        root = directory / 'attempts' / name / 'workspace/cases' / batch.name
        root.mkdir(parents=True, exist_ok=True)
        state = read(directory / 'state.json')
        state['attempts'].append(dict(id=name, stage=role, status='running'))
        save(directory / 'state.json', state)
        job = directory / 'attempts' / name / 'worker_job.json'
        save(job, dict(root=str(root), stage=role, operation='default', phase='execute',
            parameters=dict(prompt='Synthetic CPU test; no model generation.')))
        return job

    def validate(self, job, role='mm'):
        return pool.validate_job(job, digest(job), role, self.pool, self.endpoints[role])


class AuthorizationTests(PoolFixture):
    def test_two_batches_share_host_without_changing_first_plan(self):
        before = digest(self.first / 'plan.json')
        first = pool.authorize(self.first)
        first_grant = digest(self.pool / 'grants' / (first['grant_id'] + '.json'))
        second = pool.authorize(self.second)
        self.assertEqual(first['pool_id'], second['pool_id'])
        self.assertEqual(first['endpoints'], second['endpoints'])
        self.assertNotEqual(first['grant_id'], second['grant_id'])
        self.assertEqual(before, digest(self.first / 'plan.json'))
        self.assertEqual(first_grant, digest(self.pool / 'grants' / (first['grant_id'] + '.json')))

    def test_repeated_authorization_is_idempotent(self):
        first = pool.authorize(self.first)
        self.assertEqual(first, pool.authorize(self.first))
        self.assertEqual(len(list((self.pool / 'grants').glob('*.json'))), 1)

    def test_stale_batch_cannot_silently_rebind(self):
        pool.authorize(self.first)
        plan = read(self.first / 'plan.json')
        plan['changed'] = True
        save(self.first / 'plan.json', plan)
        with self.assertRaises(PermissionError):
            pool.authorize(self.first)

    def test_revoked_grant_not_reenabled_by_ensure(self):
        granted = pool.authorize(self.first)
        granted['status'] = 'revoked'
        save(self.pool / 'grants' / (granted['grant_id'] + '.json'), granted)
        with self.assertRaises(PermissionError):
            pool.authorize(self.first)

    def test_successful_binding_keeps_state_digest_and_sources(self):
        pool.authorize(self.first)
        job = self.prepare_job(self.first)
        directory = job.parents[2]
        spec = read(directory / 'spec.json')
        self.assertEqual(read(directory / 'state.json')['spec_hash'], object_hash(spec))
        self.assertEqual(spec[pool.RUN_POLICY]['batch'], str(self.first))
        self.assertEqual(spec[pool.POLICY]['pool_id'], 'test_pool')
        self.assertTrue(read(directory / 'release.json')['files'])

    def test_invalid_binding_does_not_partially_modify_run(self):
        pool.authorize(self.first)
        directory = self.root / 'runs' / 'unlisted_v1'
        for name, value in [('spec.json', dict(case_id='unlisted')), ('state.json', dict(attempts=[])),
                ('release.json', dict(files={}))]:
            save(directory / name, value)
        before = {path.name: digest(path) for path in directory.glob('*.json')}
        with self.assertRaises(PermissionError):
            pool.bind_run(directory, self.first, self.endpoints, self.devices)
        self.assertEqual(before, {path.name: digest(path) for path in directory.glob('*.json')})

    def test_legacy_host_never_stopped_or_duplicated(self):
        with patch.object(pool, 'legacy_hosts', return_value=[dict(batch='old')]), patch.object(pool, 'launch') as launch:
            with self.assertRaises(pool.LegacyResidentMigrationRequired):
                pool.ensure(self.first)
        launch.assert_not_called()

    def test_ready_pool_ensure_does_not_launch_or_reload(self):
        with patch.object(pool, 'launch') as launch, patch.object(pool, 'request',
                side_effect=lambda endpoint, payload, timeout: self.healthy('mm' if endpoint.endswith('mm.sock') else 'trellis')):
            first = pool.ensure(self.first)
            second = pool.ensure(self.second)
        launch.assert_not_called()
        self.assertEqual(first, second)
        self.assertTrue(all(item['model_loads'] == 1 for item in second.values()))

    def test_busy_model_health_does_not_wait_for_generation_socket(self):
        pool.authorize(self.first)
        for role in self.endpoints:
            save(self.pool / 'services' / role / 'status.json', dict(self.healthy(role), status='busy'))
        with patch.object(pool, 'request') as request_mock:
            result = pool.health(self.first)
        request_mock.assert_not_called()
        self.assertTrue(all(row['busy'] for row in result.values()))

    def test_stopped_or_changed_pool_never_silently_reloads(self):
        host = dict(self.host, process=dict(pid=99999999, ticks='missing'))
        save(self.pool / 'host.json', host)
        with patch.object(pool, 'launch') as launch, self.assertRaises(RuntimeError):
            pool.ensure(self.first)
        launch.assert_not_called()
        saved = read(self.pool / 'identity.json')
        saved['binding'] = dict(version='different')
        save(self.pool / 'identity.json', saved)
        with self.assertRaises(RuntimeError):
            pool.identity()

    def test_loading_host_is_waited_for_not_relaunched(self):
        save(self.pool / 'host.json', dict(self.host, status='loading'))
        save(self.pool / 'launcher.json', dict(unit='cpu-fake'))
        with patch('unattended_services_v1.unit_active', return_value=True), patch.object(pool, 'launch') as launch, \
                patch.object(pool.time, 'sleep', side_effect=lambda seconds: save(self.pool / 'host.json', self.host)), \
                patch.object(pool, 'request', side_effect=self.respond):
            pool.ensure(self.first)
        launch.assert_not_called()


class JobTests(PoolFixture):
    def setUp(self):
        super().setUp()
        pool.authorize(self.first)
        pool.authorize(self.second)
        self.job = self.prepare_job(self.first)
        self.lease = queue.turn(self.first)
        self.lease.__enter__()
        self.addCleanup(self.lease.__exit__, None, None, None)

    def test_authorized_current_job_and_original_guard(self):
        settings, root = self.validate(self.job)
        self.assertEqual(settings['stage'], 'mm')
        self.assertFalse((root / 'worker_result.json').exists())

    def test_other_queued_batch_cannot_generate_until_its_turn(self):
        second_job = self.prepare_job(self.second)
        with self.assertRaises(PermissionError):
            self.validate(second_job)

    def test_role_program_phase_and_operation_still_restricted(self):
        original_settings = read(self.job)
        for key, value in [('stage', 'trellis'), ('operation', 'novel'), ('phase', 'inspect'), ('code', 'print(1)')]:
            with self.subTest(key=key), self.assertRaises(PermissionError):
                save(self.job, dict(original_settings, **{key: value}))
                self.validate(self.job)
        save(self.job, original_settings)

    def test_completed_generation_is_never_replayed(self):
        root = Path(read(self.job)['root'])
        save(root / 'worker_result.json', dict(completed=True))
        with self.assertRaises(ValueError):
            self.validate(self.job)

    def test_wrong_endpoint_role_and_digest_rejected(self):
        with self.assertRaises(PermissionError):
            pool.validate_job(self.job, digest(self.job), 'mm', self.pool, '/tmp/wrong.sock')
        with self.assertRaises(ValueError):
            pool.validate_job(self.job, 'wrong', 'mm', self.pool, self.endpoints['mm'])

    def test_mutated_spec_or_grant_rejected(self):
        spec_path = self.job.parents[2] / 'spec.json'
        spec = read(spec_path)
        save(spec_path, dict(spec, case_id='changed'))
        with self.assertRaises(PermissionError):
            self.validate(self.job)
        save(spec_path, spec)
        grant_path = self.pool / 'grants' / (spec[pool.POLICY]['grant_id'] + '.json')
        grant = read(grant_path)
        save(grant_path, dict(grant, status='revoked'))
        with self.assertRaises(PermissionError):
            self.validate(self.job)

    def test_symlink_and_frozen_source_change_rejected(self):
        link = self.job.parent / 'link.json'
        link.symlink_to(self.job)
        with self.assertRaises(PermissionError):
            self.validate(link)
        (self.root / LEGACY_FILES[0]).write_text('CHANGED = True\n')
        with self.assertRaises(ValueError):
            self.validate(self.job)


class QueueTests(PoolFixture):
    def finish(self, batch):
        record = read(batch / 'queue.json')
        record['status'] = 'finished'
        save(batch / 'queue.json', record)

    def test_new_batch_waits_without_interleaving_or_duplicate_dispatch(self):
        entered = threading.Event()
        done = threading.Event()
        errors = []

        def second():
            try:
                with queue.turn(self.second, sleep=lambda seconds: time.sleep(.02)):
                    entered.set()
                    self.finish(self.second)
            except BaseException as error:
                errors.append(error)
            finally:
                done.set()

        with queue.turn(self.first):
            with self.assertRaises(RuntimeError):
                with queue.turn(self.first):
                    self.fail('Duplicate batch dispatched')
            thread = threading.Thread(target=second)
            thread.start()
            self.assertFalse(entered.wait(.15))
            self.assertEqual(queue.require_active(self.first)['batch'], str(self.first))
            self.finish(self.first)
        self.assertTrue(done.wait(5))
        thread.join(1)
        self.assertEqual(errors, [])
        self.assertTrue(entered.is_set())
        self.assertFalse((self.pool / 'active_batch.json').exists())

    def test_dead_waiter_does_not_block_and_budget_is_unchanged(self):
        before = digest(self.second / 'queue.json')
        save(self.pool / 'queue' / (pool.grant_id(self.first) + '.json'), dict(batch=str(self.first),
            ticket=pool.grant_id(self.first), status='waiting', submitted_at=0,
            owner=dict(pid=99999999, ticks='missing')))
        with queue.turn(self.second):
            queue.require_active(self.second)
        self.assertEqual(before, digest(self.second / 'queue.json'))
        self.assertEqual(read(self.pool / 'queue' / (pool.grant_id(self.first) + '.json'))['status'], 'interrupted')

    def test_orphaned_live_child_keeps_serial_lane_until_finished(self):
        save(self.first / 'active_child.json', dict(process=process_identity(os.getpid()), run_name='first_v1'))
        save(self.pool / 'queue' / (pool.grant_id(self.first) + '.json'), dict(batch=str(self.first),
            ticket=pool.grant_id(self.first), status='running', submitted_at=0,
            owner=dict(pid=99999999, ticks='missing')))
        waiting = []

        def drain(seconds):
            waiting.append(True)
            (self.first / 'active_child.json').unlink()

        with queue.turn(self.second, sleep=drain):
            self.assertTrue(waiting)

    def test_direct_case_needs_scheduler_parent_and_live_lease(self):
        with queue.turn(self.first):
            with self.assertRaises(PermissionError):
                queue.require_active(self.first, child=True)
            with patch.object(queue.os, 'getppid', return_value=os.getpid()):
                queue.require_active(self.first, child=True)

    def test_pause_or_exception_does_not_release_models_or_change_queue_budget(self):
        before = digest(self.pool / 'host.json')
        with self.assertRaisesRegex(ValueError, 'cpu failure'):
            with queue.turn(self.first):
                raise ValueError('cpu failure')
        self.assertEqual(before, digest(self.pool / 'host.json'))
        self.assertEqual(read(self.pool / 'queue' / (pool.grant_id(self.first) + '.json'))['status'], 'interrupted')
        with queue.turn(self.first):
            self.finish(self.first)
        self.assertEqual(read(self.pool / 'queue' / (pool.grant_id(self.first) + '.json'))['status'], 'finished')


class SocketTests(PoolFixture):
    def test_real_unix_services_reuse_both_models_across_batches(self):
        engines = {role: FakeEngine() for role in self.endpoints}
        stop = threading.Event()
        threads = []
        self.addCleanup(stop.set)
        for role in self.endpoints:
            thread = threading.Thread(target=worker.serve,
                args=(self.pool, role, self.endpoints[role], engines[role], stop), daemon=True)
            thread.start()
            threads.append(thread)
        try:
            deadline = time.monotonic() + 5
            while not all(Path(endpoint).exists() for endpoint in self.endpoints.values()):
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
            first_host = digest(self.pool / 'host.json')
            for batch in (self.first, self.second):
                pool.ensure(batch)
                with queue.turn(batch):
                    for role in self.endpoints:
                        job = self.prepare_job(batch, role)
                        payload = dict(operation='generate', job=str(job), sha256=digest(job))
                        result = request(self.endpoints[role], payload, timeout=5)
                        self.assertTrue(result['completed'], result)
                        duplicate = request(self.endpoints[role], payload, timeout=5)
                        self.assertFalse(duplicate['completed'])
                    save(batch / 'queue.json', dict(status='finished'))
            result = pool.health(self.second)
            self.assertEqual(first_host, digest(self.pool / 'host.json'))
            for role in self.endpoints:
                self.assertEqual(result[role]['model_loads'], 1)
                self.assertEqual(result[role]['jobs'], 2)
                self.assertEqual(engines[role].loads, 1)
        finally:
            stop.set()
            for thread in threads:
                thread.join(3)
                self.assertFalse(thread.is_alive())


class DefaultEntryTests(PoolFixture):
    def test_default_entry_routes_through_shared_queue_and_service(self):
        import workflow_runtime_v1 as runtime
        import workflow_policy_v1 as policy
        from ops import workflow_v1 as entry
        plan = read(self.first / 'plan.json')
        plan[policy.POLICY] = dict(settings=policy.settings())
        save(self.first / 'plan.json', plan)
        events = []

        def execute(batch):
            queue.require_active(batch)
            self.assertTrue((batch / 'resident_pool_binding.json').exists())
            self.assertIs(runtime.serial_resident.bind_run, pool.bind_run)
            with runtime.runtime_scope():
                self.assertIs(runtime.serial_resident.bind_run, pool.bind_run)
            events.append('run')
            save(batch / 'queue.json', dict(status='finished'))
            return dict(status='finished', synthetic_cpu=True)

        with patch.object(entry, 'ROOT', self.root), patch.object(runtime, 'verify_batch', return_value=plan), \
                patch('unattended_preflight_v1.probe', return_value=dict(passed=True)), \
                patch.object(entry.queue, 'run_batch', side_effect=execute), \
                patch.object(pool, 'request', side_effect=self.respond):
            result = entry.main(['run', '--batch', str(self.first), '--send'])
        self.assertEqual(result['status'], 'finished')
        self.assertEqual(events, ['run'])
        self.assertEqual(read(self.pool / 'queue' / (pool.grant_id(self.first) + '.json'))['status'], 'finished')


if __name__ == '__main__':
    unittest.main()
