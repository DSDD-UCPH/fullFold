"""One-GPU worker: per-seed featurise/infer pipeline and streamed outputs."""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import io
import json
import os
import queue
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fullFold.config import Config, config_from_dict, jax_cache_dir
from fullFold.jobs import Job, end_claim, release_claim, try_begin_claim

_LOG_LOCK = threading.Lock()


class _Bg:
    """One in-flight extract+write, or inline when disabled."""

    def __init__(self, on: bool):
        self._ex = ThreadPoolExecutor(max_workers=1) if on else None
        self._fut = None

    def submit(self, fn) -> None:
        if self._ex is None:
            fn()
            return
        if self._fut is not None:
            self._fut.result()
        self._fut = self._ex.submit(fn)

    def post(self, fn) -> None:
        """Queue ``fn`` behind the in-flight task without waiting for it."""
        if self._ex is None:
            fn()
            return
        self._fut = self._ex.submit(fn)

    def drain(self) -> None:
        if self._fut is not None:
            self._fut.result()
            self._fut = None

    def close(self) -> None:
        self.drain()
        if self._ex is not None:
            self._ex.shutdown(wait=True)
            self._ex = None


def log_event(fp, **kw) -> None:
    kw.setdefault('ts', time.time())
    line = json.dumps(kw) + '\n'
    with _LOG_LOCK:
        fp.write(line)
        fp.flush()


def padded_len(batch: dict) -> int:
    for k in ('aatype', 'token_index', 'residue_index'):
        v = batch.get(k)
        if v is not None:
            return int(v.shape[0] if hasattr(v, 'shape') else len(v))
    return -1


def _kw(cfg: Config, job: Job) -> dict:
    return dict(
        output_dir=cfg.output_dir / job.job_id, job_name=job.job_id,
        compress=cfg.compress_large_output_files,
        save_terms=cfg.save_terms_of_use)


def _mkdir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_output(**kw):
    """``post_processing.write_output``, dropping ``keep_license`` where AF3 does not have it (v3.0.4 has ``terms_of_use`` only)."""
    import inspect
    from alphafold3.model import post_processing
    if 'keep_license' not in inspect.signature(post_processing.write_output).parameters:
        kw.pop('keep_license', None)
    return post_processing.write_output(**kw)


def write_seed_outputs(*, seed, inference_results, embeddings, distogram,
                       output_dir, job_name, compress, save_terms, rank):
    from alphafold3.model import post_processing
    import numpy as np
    output_dir = _mkdir(output_dir)
    for i, result in enumerate(inference_results):
        write_output(
            inference_result=result, output_dir=_mkdir(output_dir / f'seed-{seed}_sample-{i}'),
            name=f'{job_name}_seed-{seed}_sample-{i}',
            compress=compress, keep_license=save_terms)
        score = float(result.metadata['ranking_score'])
        rank['scores'].append((seed, i, score))
        if rank['best_score'] is None or score > rank['best_score']:
            rank['best_score'], rank['best_result'] = score, result
    if embeddings:
        post_processing.write_embeddings(
            embeddings=embeddings, output_dir=_mkdir(output_dir / f'seed-{seed}_embeddings'),
            name=f'{job_name}_seed-{seed}')
    if distogram is not None:
        d = _mkdir(output_dir / f'seed-{seed}_distogram')
        with io.BytesIO() as bio:
            np.savez_compressed(bio, distogram=distogram.astype(np.float16))
            (d / f'{job_name}_seed-{seed}_distogram.npz').write_bytes(bio.getvalue())


def write_job_final(*, output_dir, job_name, compress, save_terms, rank,
                    model='alphafold3'):
    from alphafold3.model import post_processing
    from fullFold.runner import output_terms
    best = rank.get('best_result')
    if best is None:
        return
    terms = output_terms(model) if save_terms else None
    write_output(
        inference_result=best, output_dir=output_dir, terms_of_use=terms,
        name=job_name, compress=compress, keep_license=save_terms)
    with (Path(output_dir) / f'{job_name}_ranking_scores.csv').open('w') as f:
        csv.writer(f).writerows([['seed', 'sample', 'ranking_score'], *rank['scores']])


def featurise_one(fold_input, seed: int, buckets: list[int], ccd=None, cfg=None):
    from fullFold.runner import featurise_fold
    return featurise_fold(fold_input, seed, buckets, ccd=ccd, cfg=cfg)


# Parsed inputs and their CCD, per job. A job featurises once per seed, and an
# input with a large MSA is expensive to parse, so parse once. Two entries cover
# the running job and the one being prepared behind it.
_FOLDS: OrderedDict = OrderedDict()
_FOLDS_LOCK = threading.Lock()
_FOLDS_KEEP = 2


def _load_fold(job: Job):
    from alphafold3.common import folding_input
    from fullFold.runner import load_ccd
    key = (str(job.path), job.sha256)
    with _FOLDS_LOCK:
        hit = _FOLDS.get(key)
        if hit is not None:
            _FOLDS.move_to_end(key)
            return hit
    fold = folding_input.Input.from_json(job.path.read_text(), job.path)
    hit = (fold, load_ccd(fold))
    with _FOLDS_LOCK:
        hit = _FOLDS.setdefault(key, hit)
        while len(_FOLDS) > _FOLDS_KEEP:
            _FOLDS.popitem(last=False)
    return hit


def _default_feat(job, seed, shape, cfg=None):
    fold, ccd = _load_fold(job)
    return featurise_one(fold, seed, [shape], ccd=ccd, cfg=cfg)


def run_pipeline(items, cfg: Config, *, featurise_fn=None, infer_fn=None,
                 extract_fn=None, write_seed_fn=None, write_final_fn=None,
                 log_fp=None, live=None, primed=None, stats=None, seen=None,
                 bg=None, state=None) -> dict:
    """items: (job, seed, shape). Callables are injectable for CPU tests.

    `primed` is an already-featurised first queue item so job B's first seed can
    be prepared while job A infers. Shared `stats`/`seen` let compile counts
    span jobs.
    """
    featurise_fn = featurise_fn or _default_feat
    infer_fn = infer_fn or (lambda *a: (_infer(),))
    write_seed_fn = write_seed_fn or write_seed_outputs
    write_final_fn = write_final_fn or write_job_final
    bg = bg or _Bg(False)
    prefetch = max(int(cfg.prefetch), 0)
    q: queue.Queue = queue.Queue(maxsize=max(prefetch, 1))
    own_stats = stats is None
    stats = stats or {'compiles': 0, 'jobs_ok': 0, 'jobs_fail': 0, 'max_live': 0}
    seen = seen if seen is not None else set()
    if state is None:
        state = {}

    def fail(st, job, err):
        st['failed'] = True
        st['error'] = str(err)
        stats['jobs_fail'] += 1
        if log_fp:
            log_event(log_fp, event='job_failed', job=job.job_id, error=str(err))

    def _put_ok(job, seed, shape, batch, feat_ms):
        q.put(('ok', job, seed, shape, batch, feat_ms))
        if live is not None:
            live.append(1)
            stats['max_live'] = max(stats['max_live'], len(live))

    def produce():
        try:
            first = True
            for job, seed, shape in items:
                if first and primed is not None:
                    first = False
                    q.put(primed)
                    if live is not None:
                        live.append(1)
                        stats['max_live'] = max(stats['max_live'], len(live))
                    continue
                first = False
                t0 = time.time()
                try:
                    _put_ok(job, seed, shape, featurise_fn(job, seed, shape),
                            (time.time() - t0) * 1000)
                except Exception as e:
                    q.put(('feat_fail', job, seed, shape, e, ''))
        finally:
            q.put(None)

    def handle(item):
        kind, job, seed, shape = item[0], item[1], item[2], item[3]
        st = state.get(job.job_id)
        if st is None:
            st = {'rank': {'scores': [], 'best_score': None, 'best_result': None},
                  'failed': False, 'seeds_done': 0, 'infer_ms': 0.0}
            state[job.job_id] = st
            if log_fp:
                log_event(log_fp, event='job_start', job=job.job_id, shape=shape)
        if st['failed']:
            if kind == 'ok' and live:
                live.pop()
            return
        if shape not in seen:
            seen.add(shape)
            stats['compiles'] += 1
            if log_fp:
                log_event(log_fp, event='group_start', shape=shape)
        if kind == 'feat_fail':
            return fail(st, job, item[4])
        batch, feat_ms = item[4], item[5]
        ntok = padded_len(batch) if isinstance(batch, dict) else -1
        if ntok >= 0 and ntok != shape:
            if live:
                live.pop()
            return fail(st, job, f'token dim {ntok} != shape {shape}')
        t0 = time.time()
        try:
            raw = infer_fn(job, seed, batch)
            inf_ms = (time.time() - t0) * 1000
        except Exception as e:
            if live:
                live.pop()
            return fail(st, job, e)
        if live:
            live.pop()

        def finish():
            if st['failed']:
                return
            try:
                inf, emb, dist = (
                    extract_fn(job, seed, batch, raw) if extract_fn
                    else raw)
                write_seed_fn(
                    seed=seed, inference_results=inf, embeddings=emb,
                    distogram=dist, rank=st['rank'], **_kw(cfg, job))
                st['seeds_done'] += 1
                st['infer_ms'] += inf_ms
                if log_fp:
                    log_event(
                        log_fp, event='seed_done', job=job.job_id, seed=seed,
                        feat_ms=round(feat_ms, 3), infer_ms=round(inf_ms, 3))
                if st['seeds_done'] == job.n_seeds and not st['failed']:
                    write_final_fn(rank=st['rank'], model=cfg.model, **_kw(cfg, job))
                    stats['jobs_ok'] += 1
                    if log_fp:
                        log_event(
                            log_fp, event='job_done', job=job.job_id,
                            name=job.name, shape=shape, tokens=job.tokens,
                            infer_ms=round(st['infer_ms'], 3),
                            n_seeds=job.n_seeds)
            except Exception as e:
                fail(st, job, e)

        bg.submit(finish)

    if prefetch == 0:
        first = True
        for job, seed, shape in items:
            if first and primed is not None:
                first = False
                handle(primed)
                continue
            first = False
            t0 = time.time()
            try:
                handle(('ok', job, seed, shape, featurise_fn(job, seed, shape),
                        (time.time() - t0) * 1000))
            except Exception as e:
                handle(('feat_fail', job, seed, shape, e, ''))
    else:
        threading.Thread(target=produce, daemon=True).start()
        while True:
            item = q.get()
            if item is None:
                break
            handle(item)
    if own_stats:
        stats['shapes'] = sorted(seen)
    return stats


def run_jobs(chunks, cfg: Config, *, featurise_fn=None, infer_fn=None,
             extract_fn=None, write_seed_fn=None, write_final_fn=None,
             log_fp=None, live=None, setup_fn=None) -> dict:
    """chunks: (job, shape). Prefetch>0 prepares job B while job A infers.

    A job's ``done.json`` / ``failed.json`` is written as soon as its last
    seed has been extracted and written, not at the end of the bucket: the
    marker is queued on the extract thread right behind the job's last write,
    so an interrupted run loses at most the job in flight.
    """
    if featurise_fn is None:
        def featurise_fn(job, seed, shape, _cfg=cfg):
            return _default_feat(job, seed, shape, cfg=_cfg)
    stats: dict[str, Any] = {
        'compiles': 0, 'jobs_ok': 0, 'jobs_fail': 0, 'max_live': 0}
    seen: set[int] = set()
    chunks = list(chunks)
    bg = _Bg(bool(cfg.background_extract))
    state: dict[str, Any] = {}
    held: dict[str, Job] = {}  # claimed by this call and not yet settled
    pipe = dict(
        featurise_fn=featurise_fn, infer_fn=infer_fn, extract_fn=extract_fn,
        write_seed_fn=write_seed_fn, write_final_fn=write_final_fn,
        log_fp=log_fp, live=live, stats=stats, seen=seen, bg=bg, state=state)

    def _items(job, shape):
        return [(job, int(s), shape) for s in job.seeds]

    def claim_job(job):
        extra, skip = try_begin_claim(job, cfg)
        if extra is not None:
            held[job.job_id] = job
        return extra, skip

    def settle(job, extra, error=None) -> None:
        """Write the job's marker from its final state (or from ``error``)."""
        st = state.pop(job.job_id, {})
        if error is None:
            if st.get('failed'):
                error = RuntimeError(st.get('error') or 'job failed')
            elif int(st.get('seeds_done') or 0) != job.n_seeds:
                error = RuntimeError('job incomplete')
        held.pop(job.job_id, None)
        try:
            end_claim(job, cfg, extra, error=error)
        except Exception as e:  # e.g. disk full: do not take the worker down
            stats['jobs_fail'] += 1
            if log_fp:
                log_event(log_fp, event='job_failed', job=job.job_id,
                          error=f'could not write markers: {e}')

    def _run(job, shape, extra, primed=None) -> None:
        run_pipeline(_items(job, shape), cfg, primed=primed, **pipe)
        bg.post(lambda: settle(job, extra))

    def _one(job, shape, primed=None):
        extra = None
        try:
            extra, skip = claim_job(job)
            if extra is None:
                if log_fp:
                    log_event(log_fp, event='job_skip', job=job.job_id,
                              reason=skip or 'locked', shape=shape)
                return
            if log_fp:
                log_event(log_fp, event='job_prep', job=job.job_id, shape=shape)
            if setup_fn:
                setup_fn(job)
            _run(job, shape, extra, primed=primed)
        except Exception as e:
            bg.drain()
            if extra is not None:
                settle(job, extra, error=e)
            elif log_fp:
                log_event(log_fp, event='job_failed', job=job.job_id, error=str(e))
            stats['jobs_fail'] += 1

    try:
        if max(int(cfg.prefetch), 0) == 0:
            for job, shape in chunks:
                if shape not in seen:
                    bg.drain()
                _one(job, shape)
            stats['shapes'] = sorted(seen)
            return stats

        ready: queue.Queue = queue.Queue(maxsize=1)
        start_gate: queue.Queue = queue.Queue()
        stop = threading.Event()

        def prepare():
            try:
                for i, (job, shape) in enumerate(chunks):
                    extra = None
                    if i:
                        start_gate.get()
                        if stop.is_set():
                            break
                    try:
                        extra, skip = claim_job(job)
                        if extra is None:
                            if log_fp:
                                log_event(log_fp, event='job_skip',
                                          job=job.job_id, reason=skip or 'locked',
                                          shape=shape)
                            ready.put(('skip', job, None, None, None))
                            continue
                        if log_fp:
                            log_event(log_fp, event='job_prep', job=job.job_id,
                                      shape=shape)
                        if setup_fn:
                            setup_fn(job)
                        t0 = time.time()
                        seed0 = int(job.seeds[0])
                        batch = featurise_fn(job, seed0, shape)
                        primed = ('ok', job, seed0, shape, batch,
                                  (time.time() - t0) * 1000)
                        ready.put(('ready', job, shape, extra, primed))
                    except Exception as e:
                        if extra is not None:
                            settle(job, extra, error=e)
                        if log_fp:
                            log_event(log_fp, event='job_failed', job=job.job_id,
                                      error=str(e))
                        stats['jobs_fail'] += 1
                        ready.put(('skip', job, None, None, None))
            finally:
                ready.put(None)

        th = threading.Thread(target=prepare, daemon=True)
        th.start()
        try:
            while True:
                item = ready.get()
                if item is None:
                    break
                start_gate.put(True)
                kind, job, shape, extra, primed = item
                if kind != 'ready':
                    continue
                if shape not in seen:
                    bg.drain()
                try:
                    _run(job, shape, extra, primed=primed)
                except Exception as e:
                    bg.drain()
                    settle(job, extra, error=e)
                    stats['jobs_fail'] += 1
                    while True:  # let the preparer finish; its claims are released below
                        nxt = ready.get()
                        if nxt is None:
                            break
                        start_gate.put(True)
                    raise
        finally:
            # Unblock the preparer (waiting on the gate, or on a full queue) so an
            # interrupt does not sit in a join; unfinished claims are released below.
            stop.set()
            start_gate.put(True)
            deadline = time.time() + 5
            while th.is_alive() and time.time() < deadline:
                try:
                    ready.get(timeout=0.05)
                except queue.Empty:
                    pass
        stats['shapes'] = sorted(seen)
        return stats
    finally:
        try:
            bg.drain()
        finally:
            bg.close()
            # Whatever is still held never reached a verdict (interrupted, or
            # prepared but never run): hand it back instead of marking it failed.
            for job in list(held.values()):
                release_claim(job, cfg)


def _infer(*_):
    raise RuntimeError('infer_fn not bound')


def _bind_runner(cfg: Config):
    from fullFold.runner import (
        ModelRunner, install_fast_mode, install_hoists, make_model_config,
        resolve_model_dir,
    )
    install_fast_mode(cfg)
    install_hoists(cfg)
    if cfg.cycle_critic:
        from fullFold import cyclecritic
        cyclecritic.install(cfg.cc_tol, cfg.cc_min_passes, cfg.cc_fixed_passes)
        print(f'fullFold: cycle critic on (tol={cfg.cc_tol} A, '
              f'min_passes={cfg.cc_min_passes})', flush=True)
    import jax
    cache = os.environ.get('AF3SCHED_JAX_CACHE') or str(jax_cache_dir(
        cfg, physical_id=os.environ.get('CUDA_VISIBLE_DEVICES', '0')))
    Path(cache).mkdir(parents=True, exist_ok=True)
    jax.config.update('jax_compilation_cache_dir', cache)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    try:
        devices = list(jax.local_devices(backend='gpu'))
    except Exception as e:
        raise RuntimeError(
            f'JAX GPU backend unavailable (CUDA_VISIBLE_DEVICES={visible!r}): {e}'
        ) from e
    if not devices:
        raise RuntimeError(
            f'JAX found no GPU devices (CUDA_VISIBLE_DEVICES={visible!r})'
        )
    runner = ModelRunner(
        config=make_model_config(
            flash_attention_implementation=cfg.flash_attention,
            num_diffusion_samples=cfg.num_diffusion_samples,
            num_recycles=cfg.num_recycles,
            return_embeddings=cfg.save_embeddings,
            return_distogram=cfg.save_distogram,
            model_name=cfg.model),
        device=devices[0], model_dir=resolve_model_dir(cfg))
    _ = runner.model_params

    def infer(job, seed, batch):
        result = runner.run_inference(batch, jax.random.PRNGKey(seed))
        return jax.block_until_ready(result)

    def extract(job, seed, batch, raw):
        inf = runner.extract_inference_results(batch, raw, job.name)
        ntok = len(inf[0].metadata['token_chain_ids'])
        emb = runner.extract_embeddings(raw, ntok) if cfg.save_embeddings else None
        dist = runner.extract_distogram(raw, ntok) if cfg.save_distogram else None
        return inf, emb, dist
    return infer, extract


def run_probe(gpu_physical_id: str, cfg: Config) -> list[float]:
    """4-seed 1024-token probe; returns t1..t4 inference ms."""
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_physical_id)
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    from alphafold3.common import folding_input
    from fullFold.benchmark import build_probe_json
    infer, extract = _bind_runner(cfg)
    fold = folding_input.Input.from_json(
        json.dumps(build_probe_json(1024, cfg.bench_seed)))
    from fullFold.runner import load_ccd
    ccd = load_ccd(fold)
    times = []
    for seed in fold.rng_seeds:
        batch = featurise_one(fold, seed, [1024], ccd=ccd, cfg=cfg)
        t0 = time.time()
        job = type('J', (), {'name': fold.name})()
        extract(job, seed, batch, infer(job, seed, batch))
        times.append((time.time() - t0) * 1000)
    return times


def _write_input_json(job: Job, cfg: Config) -> None:
    from fullFold.runner import write_fold_input_json
    write_fold_input_json(_load_fold(job)[0], cfg.output_dir / job.job_id)


@contextlib.contextmanager
def gpu_stdio(path: Path):
    """Send this process's stdout/stderr (including C-level compile warnings) to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fp = path.open('a', buffering=1)
    prev_out, prev_err = sys.stdout, sys.stderr
    fd_out, fd_err = os.dup(1), os.dup(2)
    try:
        os.dup2(fp.fileno(), 1)
        os.dup2(fp.fileno(), 2)
        sys.stdout = fp
        sys.stderr = fp
        yield fp
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os.dup2(fd_out, 1)
        os.dup2(fd_err, 2)
        os.close(fd_out)
        os.close(fd_err)
        sys.stdout = prev_out
        sys.stderr = prev_err
        fp.close()


def worker_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--slot', type=int, default=0)
    p.add_argument('--prefetch', type=int, default=1)
    p.add_argument('--probe', action='store_true')
    p.add_argument('--gpu', default='')
    p.add_argument('--flash-attention', default='')
    p.add_argument('--mode', default='default')
    p.add_argument('--model', default='alphafold3')
    p.add_argument('--num-recycles', type=int, default=10)
    p.add_argument('--num-diffusion-samples', type=int, default=5)
    p.add_argument('--download-weights', action='store_true')
    p.add_argument('--weights-precision', default='int8')
    p.add_argument('--serve-dir', type=Path, default=None,
                   help='stay alive and take one manifest per batch from this directory')
    args = p.parse_args(argv)
    # AF3 imports absl. First logging.info() parses sys.argv; --probe/--gpu
    # are unknown to absl and would abort the process with exit 1.
    sys.argv = [sys.argv[0]]
    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    kw = dict(
        output_dir=args.output_dir, model_dir=args.model_dir,
        prefetch=args.prefetch, mode=args.mode, model=args.model,
        num_recycles=args.num_recycles,
        num_diffusion_samples=args.num_diffusion_samples,
        download_weights=args.download_weights,
        weights_precision=args.weights_precision,
    )
    if args.flash_attention:
        kw['flash_attention'] = args.flash_attention
    cfg = Config(**kw)
    if args.probe:
        print(json.dumps(run_probe(
            args.gpu or os.environ.get('CUDA_VISIBLE_DEVICES', '0'), cfg)),
              flush=True)
        return 0
    manifest = json.loads(args.manifest.read_text())
    if manifest.get('config'):
        d = dict(manifest['config'])
        d.update(output_dir=str(args.output_dir), model_dir=str(args.model_dir),
                 prefetch=args.prefetch)
        cfg = config_from_dict(d)
    log_dir = cfg.output_dir / '_af3sched'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f'gpu{args.slot}.jsonl'
    with gpu_stdio(log_dir / f'gpu{args.slot}.log'):
        infer, extract = _bind_runner(cfg)
        if cfg.fast_featurisation:
            from fullFold import featfast
            done = featfast.install(
                conf_threads=max(1, min(8, (os.cpu_count() or 2) // (max(cfg.feat_workers, 0) + 1))))
            print(f'fullFold: fast featurisation: {", ".join(done) or "none"}', flush=True)
        if args.serve_dir is None:
            _run_manifest(manifest, cfg, infer, extract, log_dir, log_path)
        else:
            _serve(args.serve_dir, args.slot, cfg, infer, extract, log_dir, log_path)
    return 0


def _manifest_chunks(manifest: dict) -> list:
    chunks = []
    for g in manifest['groups']:
        shape = int(g['shape'])
        for spec in g['jobs']:
            job = Job(
                path=Path(spec['path']), name=spec['name'],
                sha256=spec['sha256'], tokens=int(spec['tokens']),
                bucket=int(spec.get('bucket', shape)),
                seeds=tuple(spec['seeds']), exact=True)
            chunks.append((job, shape))
    return chunks


def _new_pool(chunks, cfg: Config, log_dir: Path):
    from fullFold.featpool import FeaturePool
    pool = FeaturePool(
        chunks, cfg, workers=cfg.feat_workers, log_path=log_dir / 'featpool.jsonl',
        stock_featurise=lambda job, seed, shape: _default_feat(job, seed, shape, cfg=cfg))
    print(f'fullFold: {cfg.feat_workers} featurisation workers, look-ahead {pool.ahead} items', flush=True)
    return pool


def _run_manifest(manifest: dict, cfg: Config, infer, extract, log_dir: Path, log_path: Path, pool=None):
    """Run the jobs of one manifest. ``pool`` is a feature pool that outlives the call (serve mode)."""
    chunks = _manifest_chunks(manifest)

    def setup(job):
        # Redirect only this short write. Do not wrap featurise/infer: a
        # process-wide stdout lock would serialise them and kill overlap.
        af3log = job.state_dir(cfg) / 'af3.log'
        af3log.parent.mkdir(parents=True, exist_ok=True)
        with af3log.open('a') as lf:
            with contextlib.redirect_stdout(lf), contextlib.redirect_stderr(lf):
                _write_input_json(job, cfg)

    own_pool = pool is None
    if pool is not None:
        pool.extend(chunks)
    elif cfg.feat_workers > 0 and max(int(cfg.prefetch), 0) > 0 and chunks:
        pool = _new_pool(chunks, cfg, log_dir)
    try:
        with log_path.open('a') as fp:
            run_jobs(chunks, cfg, infer_fn=infer, extract_fn=extract,
                     featurise_fn=pool.featurise if pool else None,
                     log_fp=fp, setup_fn=setup if cfg.save_input_json else None)
    finally:
        if own_pool and pool is not None:
            print(f'fullFold: {pool.summary()}', flush=True)
            pool.close()


def _serve(serve_dir: Path, slot: int, cfg: Config, infer, extract, log_dir: Path, log_path: Path) -> None:
    """Stay alive between batches: model, compiled shapes and feature pool are kept.

    The parent drops one manifest per batch into ``inbox-gpu<slot>/<id>.json`` and waits for
    ``ack-gpu<slot>/<id>.json``; ``STOP`` in ``serve_dir`` ends the loop.
    """
    from fullFold.config import write_atomic
    inbox, ack = serve_dir / f'inbox-gpu{slot}', serve_dir / f'ack-gpu{slot}'
    inbox.mkdir(parents=True, exist_ok=True)
    ack.mkdir(parents=True, exist_ok=True)
    pool = None
    if cfg.feat_workers > 0 and max(int(cfg.prefetch), 0) > 0:
        pool = _new_pool([], cfg, log_dir)
    write_atomic(serve_dir / f'ready-gpu{slot}', str(os.getpid()))
    print(f'fullFold: serving on GPU slot {slot} (pid {os.getpid()})', flush=True)
    try:
        while not (serve_dir / 'STOP').exists():
            pending = sorted(inbox.glob('*.json'))
            if not pending:
                time.sleep(0.2)
                continue
            for path in pending:
                request_id = path.stem
                manifest = json.loads(path.read_text())
                path.unlink()
                d = dict(manifest['config'])
                d.update(output_dir=str(cfg.output_dir), model_dir=str(cfg.model_dir), prefetch=cfg.prefetch)
                error, t0 = None, time.time()
                try:
                    _run_manifest(manifest, config_from_dict(d), infer, extract, log_dir, log_path, pool=pool)
                except Exception as e:  # a failed batch must not take the resident model down
                    error = f'{type(e).__name__}: {e}'
                    print(f'fullFold: batch {request_id} failed: {error}', flush=True)
                write_atomic(ack / f'{request_id}.json', json.dumps({'error': error, 'seconds': time.time() - t0}))
    finally:
        if pool is not None:
            print(f'fullFold: {pool.summary()}', flush=True)
            pool.close()


if __name__ == '__main__':
    raise SystemExit(worker_main())
