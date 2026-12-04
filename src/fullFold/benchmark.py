"""GPU discovery and 1024-token compile/throughput probe."""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

from fullFold.config import Config, host_id, worker_environ, write_atomic
from fullFold.scheduling import (
    STANDARD, TimingRef, compilation_modifier, inference_modifier,
)

T_REF_S = 59.423  # A100 tokamax inference-only seconds at bucket 1024
COST_UNIT_US = 1_000_000  # 1.0 = one compile or inference at bucket 1024
UNPROBED_KEY = 'unprobed'


@dataclass(frozen=True)
class Gpu:
    slot: int
    physical_id: str
    uuid: str
    pci_bus_id: str
    device_kind: str
    memory_bytes: int


@dataclass(frozen=True)
class Bench:
    t_ms: tuple[float, float, float, float]
    s_ms: float
    r_ms: float
    contaminated: bool
    host: str
    gpu_key: str


def gpu_multiplier(bench: Bench) -> float:
    """m_gpu = S_1024 / T_REF from the probe's inference-only time."""
    s_s = bench.s_ms / 1000.0
    if T_REF_S <= 0 or s_s <= 0:
        return 1.0
    return s_s / T_REF_S


def predict_inference_s(
    m_gpu: float, bucket: int, ref: TimingRef = STANDARD,
) -> float:
    """T_predicted = m_gpu * inference_modifier(bucket) * T_REF, in seconds."""
    return m_gpu * inference_modifier(bucket, ref) * T_REF_S


def compile_overhead_ms(
    bench: Bench, shape: int, ref: TimingRef = STANDARD,
) -> float:
    """Probe R at 1024 scaled by the CSV compile modifier (last-row above 5216)."""
    return bench.r_ms * compilation_modifier(shape, ref)


def summarise_timings(t_ms: tuple[float, ...] | list[float]) -> tuple[float, float, bool]:
    """Tokamax pays compile on seeds 1 and 2; seeds 3–4 are steady-state inference.

    ``contaminated`` means S is unusable (t3 vs t4 disagree). Negative R is a
    warm cache or inverted compile, not a reason to ignore throughput.
    """
    t = tuple(float(x) for x in t_ms)
    s = (t[2] + t[3]) / 2.0
    r = t[0] + t[1] - 2.0 * s
    contaminated = s > 0 and abs(t[2] - t[3]) / s > 0.25
    return s, r, contaminated


def nvidia_smi() -> list[dict]:
    cmd = [
        'nvidia-smi',
        '--query-gpu=index,uuid,pci.bus_id,name,memory.total',
        '--format=csv,noheader,nounits',
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return []
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 5:
            continue
        try:
            mem = int(float(parts[4])) * 1024 * 1024
        except ValueError:
            mem = 0
        rows.append({
            'index': parts[0], 'uuid': parts[1], 'pci': parts[2],
            'name': parts[3], 'memory_bytes': mem,
        })
    rows.sort(key=lambda r: r['pci'])
    return rows


def discover_gpus(cfg: Config, rows: list[dict] | None = None) -> list[Gpu]:
    rows = list(rows if rows is not None else nvidia_smi())
    env = os.environ.get('CUDA_VISIBLE_DEVICES')
    wanted = list(cfg.gpus) if cfg.gpus else (
        [x.strip() for x in env.split(',') if x.strip()]
        if env not in (None, '') else []
    )
    if wanted:
        selected = []
        for w in wanted:
            hit = next((r for r in rows if r['index'] == w or r['uuid'] == w), None)
            if hit is None and rows:
                raise ValueError(f'GPU {w!r} is not in nvidia-smi output')
            if hit:
                selected.append(hit)
        rows = selected
    gpus = [
        Gpu(slot=i, physical_id=r['index'], uuid=r['uuid'],
            pci_bus_id=r['pci'], device_kind=r['name'],
            memory_bytes=int(r['memory_bytes']))
        for i, r in enumerate(rows)
    ]
    if not gpus:
        raise RuntimeError('no GPUs discovered (nvidia-smi empty and no --gpus)')
    return gpus


@functools.lru_cache(maxsize=None)
def _dist_version(*names: str) -> str:
    """Version of the first installed distribution in ``names`` (no import)."""
    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return ''


def runtime_versions() -> tuple[str, str]:
    """(jax, alphafold3) version strings for the probe-cache key.

    Read from package metadata, so the parent never imports JAX. A probe is a
    measurement of one software stack: a new JAX/XLA, AlphaFold 3 or af3-faster
    changes S and R, so it must not reuse the old file.
    """
    jax = _dist_version('jax')
    if jax and (jaxlib := _dist_version('jaxlib')):
        jax = f'{jax}+{jaxlib}'
    af3 = _dist_version('alphafold3')
    if faster := _dist_version('af3-faster', 'af3_faster'):
        af3 = f'{af3}+faster{faster}'
    return jax, af3


def bench_variant(cfg: Config) -> str:
    """Active hoists and explicitly disabled fast-mode levers, for cache keys."""
    parts = list(cfg.hoists)
    if cfg.mode == 'fast':
        if cfg.sampler_bf16 is False:
            parts.append('no-sampler-bf16')
        if cfg.hoist_logits is False:
            parts.append('no-hoist-logits')
    return '+'.join(parts) if parts else 'none'


def gpu_key(
    gpu: Gpu, jax_version: str = '', af3_version: str = '',
    mode: str = 'off', model: str = 'alphafold3', hoists: str = 'none',
) -> str:
    return (
        f'{gpu.pci_bus_id}|{gpu.device_kind}|{jax_version}|{af3_version}'
        f'|{mode}|{model}|h={hoists}'
    )


def cache_path(
    cfg: Config, gpu: Gpu, jax_version: str | None = None,
    af3_version: str | None = None,
) -> Path:
    if jax_version is None or af3_version is None:
        jax, af3 = runtime_versions()
        jax_version = jax if jax_version is None else jax_version
        af3_version = af3 if af3_version is None else af3_version
    key = gpu_key(
        gpu, jax_version, af3_version, cfg.mode, cfg.model, bench_variant(cfg))
    return cfg.cache_dir / f'{host_id()}__{key}.json'


def load_bench(path: Path) -> Bench | None:
    """The cached probe, or None when absent or unreadable (a miss, not a crash)."""
    try:
        d = json.loads(path.read_text())
        t = tuple(float(x) for x in d['t_ms'])
        if len(t) != 4:
            return None
        host, key = d.get('host', ''), d.get('gpu_key', '')
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    s, r, cont = summarise_timings(t)
    return Bench(t_ms=t, s_ms=s, r_ms=r, contaminated=cont, host=host, gpu_key=key)


def save_bench(path: Path, bench: Bench) -> None:
    write_atomic(path, json.dumps(asdict(bench), indent=2))


def build_probe_json(n_tokens: int = 1024, rng_seed: int = 42) -> dict:
    import random
    aa = list('ACDEFGHIKLMNPQRSTVWY')
    rng = random.Random(rng_seed)
    seq = ''.join(rng.choices(aa, k=n_tokens))
    msa = [f'>query\n{seq}\n']
    for i in range(31):
        msa.append(f'>seq_{i+1}\n' + ''.join(rng.choices(aa, k=n_tokens)) + '\n')
    return {
        'name': f'fullFold_bench_{n_tokens}',
        'modelSeeds': [0, 1, 2, 3],
        'sequences': [{
            'protein': {
                'id': 'A', 'sequence': seq,
                'unpairedMsa': ''.join(msa), 'pairedMsa': '', 'templates': [],
            }
        }],
        'dialect': 'alphafold3', 'version': 3,
    }


def unprobed_bench() -> Bench:
    """Unit-cost stand-in when no probe has been run for this GPU kind.

    ``to_scheduler_gpu`` maps this to ``(COST_UNIT_US, COST_UNIT_US)`` so the
    CSV modifiers are used as relative cost, not wall-clock microseconds.
    Not written to the on-disk probe cache.
    """
    t = (1500.0, 1500.0, 1000.0, 1000.0)
    s, r, _ = summarise_timings(t)
    return Bench(t_ms=t, s_ms=s, r_ms=r, contaminated=False,
                 host='', gpu_key=UNPROBED_KEY)


def is_probed(bench: Bench) -> bool:
    return bench.gpu_key != UNPROBED_KEY


def to_scheduler_gpu(bench: Bench) -> tuple[int, int]:
    """(compile_us, infer_us_1024) for scheduling.py.

    ``m_gpu = S_1024 / T_REF`` from the probe; inference at bucket b is
    ``m_gpu * f(b/1024) * T_REF``. Unprobed benches use modifier units.
    """
    if not is_probed(bench):
        return COST_UNIT_US, COST_UNIT_US
    compile_us = max(int(round(compile_overhead_ms(bench, 1024) * 1000)), 0)
    infer_us_1024 = max(1, int(round(gpu_multiplier(bench) * T_REF_S * 1e6)))
    return compile_us, infer_us_1024


def _probe_timings(stdout: str) -> list:
    """The probe prints its timings as a JSON list; af3-faster may print report lines after it."""
    for line in reversed(stdout.strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, list) and value and all(isinstance(x, (int, float)) for x in value):
            return value
    raise RuntimeError(f'probe printed no timing list; stdout tail: {stdout.strip()[-500:]!r}')


def measure(gpu: Gpu, cfg: Config) -> Bench:
    """Spawn a per-GPU probe subprocess so the parent never initialises JAX."""
    env = worker_environ(
        cfg, gpu.physical_id, pci_bus_id=gpu.pci_bus_id,
        device_kind=gpu.device_kind, memory_bytes=gpu.memory_bytes)
    cmd = [
        sys.executable, '-m', 'fullFold.worker', '--probe',
        '--gpu', str(gpu.physical_id),
        '--model-dir', str(cfg.model_dir),
        '--output-dir', str(cfg.output_dir),
        '--flash-attention', cfg.flash_attention,
        '--mode', cfg.mode,
        '--model', cfg.model,
        '--num-recycles', str(cfg.num_recycles),
        '--num-diffusion-samples', str(cfg.num_diffusion_samples),
        '--weights-precision', cfg.weights_precision,
    ]
    if cfg.download_weights:
        cmd.append('--download-weights')
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        detail = (r.stderr or r.stdout or '(no output)').strip()
        raise RuntimeError(
            f'probe on GPU {gpu.physical_id} exited {r.returncode}:\n{detail}'
        )
    t = _probe_timings(r.stdout)
    s, r_ms, cont = summarise_timings(t)
    jax, af3 = runtime_versions()
    b = Bench(
        t_ms=tuple(t), s_ms=s, r_ms=r_ms, contaminated=cont,
        host=host_id(),
        gpu_key=gpu_key(gpu, jax, af3, cfg.mode, cfg.model, bench_variant(cfg)),
    )
    if cont:
        # A noisy probe would otherwise pin this GPU to the round-robin fallback
        # until --force-benchmark. Use it for this run only.
        warnings.warn(
            f'contaminated benchmark on GPU {gpu.physical_id} (not cached): t={t}')
    else:
        save_bench(cache_path(cfg, gpu), b)
    return b


def _one_per_kind(gpus: list[Gpu]) -> list[Gpu]:
    seen: set[str] = set()
    out: list[Gpu] = []
    for g in gpus:
        if g.device_kind in seen:
            continue
        seen.add(g.device_kind)
        out.append(g)
    return out


def get_or_measure(
    gpus: list[Gpu], cfg: Config, measure_fn=None, *, require: bool = False,
) -> list[tuple[Gpu, Bench]]:
    """Load or produce a Bench per GPU.

    A cache hit on one card is reused for every selected GPU of that
    ``device_kind``. Live probes run when ``require`` / ``force_benchmark``
    is set, or when more than one kind is selected and some kind still has
    no sample. Otherwise missing identical GPUs get ``unprobed_bench``.
    ``require=True`` probes every remaining cache miss and never synthesizes
    unit benches.
    """
    measure_fn = measure_fn or measure
    by_slot: dict[int, Bench] = {}
    kind_sample: dict[str, Bench] = {}
    if not cfg.force_benchmark:
        for g in gpus:
            b = load_bench(cache_path(cfg, g))
            if b is None:
                continue
            by_slot[g.slot] = b
            kind_sample.setdefault(g.device_kind, b)
        for g in gpus:
            if g.slot in by_slot:
                continue
            sample = kind_sample.get(g.device_kind)
            if sample is not None:
                by_slot[g.slot] = sample
    missing = [g for g in gpus if g.slot not in by_slot]
    if missing:
        kinds = {g.device_kind for g in gpus}
        must_probe = require or cfg.force_benchmark or len(kinds) > 1
        if must_probe:
            targets = (
                missing if (require or cfg.force_benchmark)
                else _one_per_kind(missing)
            )
            n = len(targets)
            gpu_word = 'GPU' if n == 1 else 'GPUs'
            print(
                f'A few-minute benchmark of the available GPUs is running '
                f'({n} {gpu_word}).',
                file=sys.stderr,
            )
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=n) as ex:
                benches = list(ex.map(lambda g: measure_fn(g, cfg), targets))
            probed_kind: dict[str, Bench] = {}
            for g, b in zip(targets, benches):
                by_slot[g.slot] = b
                probed_kind[g.device_kind] = b
            for g in missing:
                if g.slot not in by_slot:
                    by_slot[g.slot] = probed_kind[g.device_kind]
        else:
            unit = unprobed_bench()
            for g in missing:
                by_slot[g.slot] = unit
    return [(g, by_slot[g.slot]) for g in gpus]
