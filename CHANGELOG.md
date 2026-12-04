# Changelog

## 0.1.4

* New: `fullfold serve` keeps the GPU workers (model, compiled shapes, featurisation workers) loaded between batches.
* New: `--xla-mem-fraction-gpu ID=FRACTION` sets the memory fraction of one GPU.
* Fix: `--model openfold3` on ColabFold 3.1.7, which keeps `model_features` in another module.
* Fix: the benchmark probe is read correctly when af3-faster prints report lines after it.
* Shorter README; all settings are in `docs/reference.md`.
* New, optional: `--cycle-critic` (`--cc-tol`, `--cc-min-passes`): analytic CycleCritic-style recycling early exit (arXiv 2610.40665). After each trunk pass the
  distogram head's expected distance is compared with the previous pass; recycling stops when the mean change (all pairs and cross-chain pairs) is below `--cc-tol` A (default 0.01, `--cc-min-passes` 3).
  Off by default; `--cc-fixed-passes N` runs exactly N trunk passes (research control).
  Validation (11 targets x 5 seeds): ~36% fewer trunk passes (~1.2x faster inference on small targets), median CA-RMSD to the full run 0.16 A,
  no significant ranking/pLDDT/pTM change, 11% of runs farther from the full run than every other full seed (chance level ~20%). Savings come from rigid
  targets; flexible/multi-domain targets mostly run all passes, and tp53 was a counterexample (stopped early, 3/5 seeds outside the seed floor).
  Treat as opt-in for rigid, well-folded targets. not bitwise-identical to a full run when on. See `src/fullFold/cyclecritic.py`.
* Fix: feature-pool worker processes exit when their parent dies (a SIGKILLed GPU worker used to leave them behind as orphans holding GBs of RAM).
* Fix: ColabFold detection looks at every package location of `alphafold3`; an editable scikit-build install lists the compiled-extension build dir first,
  which made `--model openfold3` fail with "requires a ColabFold alphafold3 install".

## 0.1.3

* **Featurisation workers**: each GPU worker keeps up to `2N+2` upcoming (job, seed) items featurising in `N` CPU-only processes
  (`--feat-workers N`, default `2`, `0` = featurise in the worker as before). The first two items are checked bitwise against
  in-process featurisation; a mismatch, a failing child or an unknown item falls back to in-process featurisation.
  Log: `_af3sched/featpool.jsonl`.
* **Fast featurisation** for AlphaFold 3 v3.0.4 (`--no-fast-featurisation` / `FULLFOLD_FAST_FEAT=0` to disable): an exact,
  vectorised `extract_msa_features` and threaded RDKit reference conformers with replayed seeds. Gated on the sha256 of the
  installed AF3 functions; any other source (e.g. a modified or newer fork) is left untouched and says so.
* Fix: AF3 v3.0.4's `write_output` has no `keep_license` argument; it is now dropped when unsupported (jobs failed after inference).
* Fix: hoist fingerprints are valid for Python 3.12-3.14 `ast.dump` output as well, so the hoists are enabled on those versions.
* Fix: look-ahead bookkeeping when jobs are skipped (claimed by another worker).
