"""`fullfold serve`: resident workers take one manifest per batch; the pool is extended instead of rebuilt."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fullFold import engine, worker
from fullFold.config import Config, config_to_dict
from fullFold.jobs import Job

from test_engine import _benches, _write_job


def _wait(predicate, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_worker_serve_loop_runs_each_manifest_and_acks(tmp_path, monkeypatch):
    cfg = Config(output_dir=tmp_path / 'out', model_dir=tmp_path, feat_workers=0)
    ran = []
    monkeypatch.setattr(worker, '_run_manifest',
                        lambda manifest, cfg, infer, extract, log_dir, log_path, pool=None: ran.append(manifest['tag']))
    serve = tmp_path / 'serve'
    log_dir = cfg.output_dir / '_af3sched'
    log_dir.mkdir(parents=True)
    thread = threading.Thread(target=worker._serve, args=(serve, 0, cfg, None, None, log_dir, log_dir / 'gpu0.jsonl'))
    thread.start()
    try:
        assert _wait(lambda: (serve / 'ready-gpu0').is_file())
        for tag in ('one', 'two'):
            (serve / 'inbox-gpu0' / f'{tag}.json').write_text(json.dumps({'config': config_to_dict(cfg), 'groups': [], 'tag': tag}))
            assert _wait(lambda: (serve / 'ack-gpu0' / f'{tag}.json').is_file())
            assert json.loads((serve / 'ack-gpu0' / f'{tag}.json').read_text())['error'] is None
        assert ran == ['one', 'two']
        monkeypatch.setattr(worker, '_run_manifest', lambda *a, **k: 1 / 0)       # a failing batch must not end the loop
        (serve / 'inbox-gpu0' / 'bad.json').write_text(json.dumps({'config': config_to_dict(cfg), 'groups': []}))
        assert _wait(lambda: (serve / 'ack-gpu0' / 'bad.json').is_file())
        assert 'ZeroDivisionError' in json.loads((serve / 'ack-gpu0' / 'bad.json').read_text())['error']
        assert thread.is_alive()
    finally:
        (serve / 'STOP').write_text('stop')
        thread.join(timeout=10)
    assert not thread.is_alive()


def test_serve_batch_plans_hands_manifests_to_every_gpu_and_collects_acks(tmp_path):
    inputs = tmp_path / 'in'
    for i in range(4):
        _write_job(inputs, f'job{i}', 100 + i)
    cfg = Config(output_dir=tmp_path / 'out', model_dir=tmp_path)
    benches = _benches()
    gpus = [g for g, _ in benches]
    serve = engine._serve_dir(cfg)
    for g in gpus:
        (serve / f'inbox-gpu{g.slot}').mkdir(parents=True)
        (serve / f'ack-gpu{g.slot}').mkdir(parents=True)
    seen = {}

    def fake_workers():
        end = time.time() + 20
        while time.time() < end and len(seen) < len(gpus):
            for g in gpus:
                for path in (serve / f'inbox-gpu{g.slot}').glob('*.json'):
                    seen[g.slot] = json.loads(path.read_text())
                    (serve / f'ack-gpu{g.slot}' / path.name).write_text(json.dumps({'error': None, 'seconds': 0.1}))
                    path.unlink()
            time.sleep(0.02)

    thread = threading.Thread(target=fake_workers)
    thread.start()
    response = engine._serve_batch(cfg, {'id': 'r1', 'input_dir': str(inputs)}, benches, gpus, [])
    thread.join()
    assert response['rc'] == 0 and response['errors'] == [] and response['planned_jobs'] == 4
    assert sorted(seen) == [0, 1]
    assert sum(len(g['jobs']) for m in seen.values() for g in m['groups']) == 4
    assert 'workers finished' in response['report']


def test_serve_batch_without_pending_jobs_answers_immediately(tmp_path):
    (tmp_path / 'in').mkdir()
    cfg = Config(output_dir=tmp_path / 'out', model_dir=tmp_path)
    benches = _benches()
    response = engine._serve_batch(cfg, {'id': 'r2', 'input_dir': str(tmp_path / 'in')}, benches, [g for g, _ in benches], [])
    assert response['rc'] == 0 and response['planned_jobs'] == 0 and 'nothing to run' in response['report']


def test_serve_batch_reports_worker_errors(tmp_path):
    inputs = tmp_path / 'in'
    _write_job(inputs, 'job0', 100)
    cfg = Config(output_dir=tmp_path / 'out', model_dir=tmp_path)
    benches = _benches()
    gpus = [g for g, _ in benches]
    serve = engine._serve_dir(cfg)
    for g in gpus:
        (serve / f'inbox-gpu{g.slot}').mkdir(parents=True)
        (serve / f'ack-gpu{g.slot}').mkdir(parents=True)

    def fake_workers():
        end = time.time() + 20
        done = set()
        while time.time() < end and len(done) < len(gpus):
            for g in gpus:
                for path in (serve / f'inbox-gpu{g.slot}').glob('*.json'):
                    (serve / f'ack-gpu{g.slot}' / path.name).write_text(json.dumps({'error': 'OOM' if g.slot else None, 'seconds': 0}))
                    path.unlink()
                    done.add(g.slot)
            time.sleep(0.02)

    thread = threading.Thread(target=fake_workers)
    thread.start()
    response = engine._serve_batch(cfg, {'id': 'r3', 'input_dir': str(inputs)}, benches, gpus, [])
    thread.join()
    assert response['rc'] == 1 and response['errors'] == ['GPU 1: OOM']


def test_server_stops_when_its_client_is_gone(tmp_path):
    import os
    serve = tmp_path / 'serve'
    serve.mkdir()
    assert engine._client_alive(serve)                       # no client registered
    (serve / 'client.pid').write_text(str(os.getpid()))
    assert engine._client_alive(serve)
    (serve / 'client.pid').write_text('99999999')
    assert not engine._client_alive(serve)
