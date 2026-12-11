"""argparse -> Config -> one function. No scheduling logic here."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fullFold import af3args
from fullFold.af3args import AbslBool, add_run_alphafold_flags
from fullFold.banner import print_banner
from fullFold.config import DEFAULT_BUCKETS, POLICIES, Config, config_from_dict


def _buckets(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(',')) if s else DEFAULT_BUCKETS


def _add_io(p: argparse.ArgumentParser) -> None:
    p.add_argument('--input-dir', '--input_dir', type=Path, default=None)
    p.add_argument('--json-path', '--json_path', type=Path, default=None)
    p.add_argument('--output-dir', '--output_dir', type=Path, required=True)


def _add_sched(p: argparse.ArgumentParser, *, colabfold: bool) -> None:
    p.add_argument('--model-dir', '--model_dir', type=Path, default=Config.model_dir)
    p.add_argument('--gpus', default='')
    p.add_argument('--no-prefetch', dest='prefetch', action='store_const',
                   const=0, default=1)
    p.add_argument('--no-background-extract', dest='background_extract',
                   action='store_false')
    p.add_argument('--feat-workers', '--feat_workers', type=int, default=2,
                   help='Featurisation processes working ahead of each GPU (default 2; 0 = featurise in the '
                        'GPU worker process as before). Each GPU gets its own set. Ignored with --no-prefetch.')
    p.add_argument('--no-fast-featurisation', dest='fast_featurisation', action='store_false',
                   help='Do not apply the exact featurisation speed-ups for AF3 v3.0.4')
    p.add_argument('--policy', choices=POLICIES,
                   default='search')
    p.add_argument('--plan-effort', '--plan_effort', type=int, choices=(0, 1, 2),
                   default=1, help='Search budget of --policy search (0 fastest, 2 thorough)')
    p.add_argument('--bucket-mode', choices=('ladder', 'free'), default='free')
    p.add_argument(
        '--reference', choices=('standard', 'fast'), default='standard',
        help='Timing reference for scheduling. fast uses Anthropic fast-mode '
             'compile and inference modifiers.',
    )
    p.add_argument('--buckets', type=_buckets, default=DEFAULT_BUCKETS)
    p.add_argument('--bucket-margin', type=float, default=0.05)
    p.add_argument('--stale-lock-seconds', type=int, default=900)
    p.add_argument('--retry-failed', action='store_true')
    p.add_argument('--force-benchmark', action='store_true')
    p.add_argument('--bench-seed', type=int, default=42)
    p.add_argument('--cache-dir', type=Path, default=Config.cache_dir)
    p.add_argument('--exact-tokens', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--jax-compilation-cache-dir', '--jax_compilation_cache_dir',
                   type=Path, default=None)
    p.add_argument('--xla-mem-fraction', type=float, default=None)
    p.add_argument('--xla-mem-fraction-gpu', action='append', default=[], metavar='ID=FRACTION',
                   help='Memory fraction of one GPU (physical id), overriding --xla-mem-fraction; repeatable')
    p.add_argument('--save-embeddings', '--save_embeddings',
                   action=AbslBool, default=False)
    p.add_argument('--save-distogram', '--save_distogram',
                   action=AbslBool, default=False)
    p.add_argument('--compress-large-output-files', '--compress_large_output_files',
                   action=AbslBool, default=False)
    p.add_argument('--no-save-data-json', dest='save_input_json', action='store_false',
                   help='Skip writing <job>_data.json into each output dir '
                        '(avoids re-inlining shared MSAs and parsing inputs in the GPU worker)')
    p.add_argument('--num-recycles', '--num_recycles', type=int, default=10)
    p.add_argument('--cycle-critic', '--cycle_critic', action=AbslBool, default=False,
                   help='Stop recycling early once the distogram stops changing '
                        '(analytic CycleCritic-style gate, arXiv 2610.40665).')
    p.add_argument('--cc-tol', '--cc_tol', type=float, default=0.01,
                   help='Cycle critic: stop when mean |change in expected distance| '
                        '(A) between passes is below this, all pairs and interface. '
                        'Default 0.01 saves ~1/3 of trunk passes on rigid targets; flexible/multi-domain '
                        'targets usually never trigger it (see CHANGELOG).')
    p.add_argument('--cc-fixed-passes', '--cc_fixed_passes', type=int, default=0,
                   help='Cycle critic research control: run exactly N trunk passes (needs --cycle-critic).')
    p.add_argument('--cc-min-passes', '--cc_min_passes', type=int, default=3,
                   help='Cycle critic: minimum trunk passes before stopping (>=2).')
    p.add_argument('--num-diffusion-samples', '--num_diffusion_samples',
                   type=int, default=5)
    p.add_argument('--flash-attention', '--flash_attention_implementation',
                   default='triton')
    add_run_alphafold_flags(p, colabfold=colabfold)


def _cfg(ns: argparse.Namespace) -> Config:
    kw = {n: getattr(ns, n) for n in Config.__dataclass_fields__ if hasattr(ns, n)}
    g = kw.get('gpus', ())
    if isinstance(g, str):
        kw['gpus'] = tuple(x for x in g.split(',') if x)
    kw['xla_mem_fraction_gpu'] = tuple(kw.get('xla_mem_fraction_gpu') or ())
    if kw.get('input_dir') is None:
        kw['input_dir'] = Path('.')
    return config_from_dict(kw)


def main(argv: list[str] | None = None) -> int:
    print_banner()
    argv = list(sys.argv[1:] if argv is None else argv)
    colabfold = af3args.colabfold_installed()
    parser = argparse.ArgumentParser(prog='fullFold')
    sub = parser.add_subparsers(dest='cmd', required=True)

    for name in ('scan', 'plan', 'run', 'serve'):
        p = sub.add_parser(name)
        _add_io(p)
        _add_sched(p, colabfold=colabfold)
        if name == 'run':
            p.add_argument('-v', '--verbose', action='store_true',
                           help='Show per-GPU progress bars during the run')

    p = sub.add_parser('benchmark')
    p.add_argument('--output-dir', '--output_dir', type=Path, default=Path('.'))
    p.add_argument('--input-dir', '--input_dir', type=Path, default=Path('.'))
    p.add_argument('--json-path', '--json_path', type=Path, default=None)
    _add_sched(p, colabfold=colabfold)

    p = sub.add_parser('template')
    p.add_argument('--template', type=Path, required=True)
    p.add_argument('--records', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--type', dest='record_type', default='protein',
                   choices=('protein', 'rna', 'dna', 'ligand'),
                   help='Kind of FASTA / CSV sequence records (SMILES are always '
                        'ligands). "ligand" is accepted only to explain why a '
                        'FASTA cannot hold one.')

    args = parser.parse_args(argv)
    if args.cmd != 'template':
        err = af3args.finalize_args(args, colabfold=colabfold)
        if err:
            print(err, file=sys.stderr)
            return 2
        if args.mode is None:
            if af3args.af3_faster_installed():
                args.mode = 'fast'
                print(
                    'fullFold: af3-faster detected, using --mode fast '
                    '(pass --mode default for exact-math hoists only, '
                    '--mode off for stock AF3).',
                    file=sys.stderr,
                )
            else:
                args.mode = 'default'
        if args.mode == 'fast' and not af3args.af3_faster_installed():
            print('fullFold: --mode fast requires the af3-faster package.',
                  file=sys.stderr)
            return 2
        from fullFold.hoists import evaluate_hoists, notices
        statuses = evaluate_hoists(
            mode=args.mode, af3_faster=af3args.af3_faster_installed())
        args.hoists = tuple(
            n for n in (
                'cond_share', 'atom_cond_hoist', 'diffusion_hoist',
                'hoist_logits',
            ) if statuses[n].active
            and not (n == 'hoist_logits' and args.hoist_logits is False)
        )
        for line in notices(statuses):
            print(line, file=sys.stderr)
        if args.mode == 'fast' and not af3args.flag_set(argv, 'reference'):
            args.reference = 'fast'
        args.buckets_explicit = af3args.flag_set(argv, 'buckets')
        if args.mode == 'fast' and args.buckets_explicit:
            bad = [b for b in args.buckets if b % 64]
            if bad:
                print(
                    f'fullFold: --buckets {list(bad)} are not multiples of 64; '
                    'FlashPairformer fast mode prefers multiples of 64.',
                    file=sys.stderr,
                )
        for note in af3args.argument_warnings(args):
            print(note, file=sys.stderr)
    cfg = _cfg(args)
    if args.cmd == 'scan':
        from fullFold.engine import cmd_scan
        return cmd_scan(cfg)
    if args.cmd == 'benchmark':
        from fullFold.engine import cmd_benchmark
        return cmd_benchmark(cfg)
    if args.cmd == 'plan':
        from fullFold.engine import cmd_plan
        return cmd_plan(cfg)
    if args.cmd == 'run':
        from fullFold.engine import cmd_run
        return cmd_run(cfg)
    if args.cmd == 'serve':
        from fullFold.engine import cmd_serve
        return cmd_serve(cfg)
    if args.cmd == 'template':
        from fullFold.templates import cmd_template
        return cmd_template(cfg)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
