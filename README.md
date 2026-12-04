# fullFold: unlocking the full speed of AF3!

**fullFold** runs AlphaFold 3 inference efficiently on one or more GPUs, with a focus on high-throughput work. It can boost throughput by up to **3-fold**: CPU work moves to background processes so the GPU stays busy, and compile sizes are chosen to balance compilation against inference. The more jobs you run, the greater the impact. Mixed GPUs are supported; each gets a share of the jobs that matches its speed.

It does not edit the AlphaFold 3 source tree, and it does not run the data pipeline: inputs must already contain their MSA and template fields (`""` for MSA-free).

## Install

Python 3.12+ with DeepMind's `alphafold3>=3.0.2` already installed ([from scratch](https://github.com/DSDD-UCPH/fullFold/blob/main/docs/installation.md)):

```bash
pip install fullfold
pip install af3-faster   # optional: faster kernels, used automatically
```

## Run

```bash
fullfold run --input-dir jobs/ --output-dir results/ --model-dir /path/to/models
```

Run the same command again to resume: finished jobs are skipped. `--dry-run` shows the plan only. The flags of `run_alphafold.py` work too.

| Option | |
|---|---|
| `--mode fast` | af3-faster kernels (default when af3-faster is installed) |
| `--mode default` | AlphaFold 3 with diffusion work that is normally repeated done once |
| `--mode off` | stock AlphaFold 3 |
| `--model openfold3` | OpenFold3 weights (ColabFold build only) |
| `--gpus 0,1` | GPUs to use (default: all) |

## Set up a screen

Add every ligand, peptide or protein of a file to one prepared input, then run the folder:

```bash
fullfold template --template receptor.json --records ligands.smi --output-dir jobs/
fullfold template --template receptor.json --records binders.fasta --type protein --output-dir jobs/
```

Added proteins are MSA-free; the chains in the template keep theirs.

## More

- [docs/reference.md](https://github.com/DSDD-UCPH/fullFold/blob/main/docs/reference.md): all commands, modes, settings and output files
- [docs/design.md](https://github.com/DSDD-UCPH/fullFold/blob/main/docs/design.md): the cost model and the planner
- [examples/demo.sh](https://github.com/DSDD-UCPH/fullFold/blob/main/examples/demo.sh): a walkthrough, including stopping and resuming
- [CHANGELOG.md](https://github.com/DSDD-UCPH/fullFold/blob/main/CHANGELOG.md)

## Citing fullFold

A preprint or publication describing **fullFold** is not yet available. In the meantime, if you use fullFold in your work, please cite this GitHub repository and the specific version used:

> Verhellen, J. & Kooistra, A. J. **fullFold: Unlocking the Full Speed of AlphaFold 3.** Version `<version>`. GitHub: `https://github.com/DSDD-UCPH/fullFold`.

For reproducibility, please replace `<version>` with the fullFold release used in your analysis (for example, `v0.1.4`). If you used an unreleased version, please cite the corresponding Git commit hash in addition to the repository URL.

Once a preprint or publication becomes available, the recommended citation will be updated here.

The default-mode hoists are modified copies of Anthropic's AlphaFold 3 JAX kit as shipped in [af3-faster](https://github.com/DSDD-UCPH/af3-faster), reproducing DeepMind AlphaFold 3 v3.0.4 diffusion code. The hoist design originates in [sokrypton/alphafold3](https://github.com/sokrypton/alphafold3) (Sergey Ovchinnikov's modified alphafold3  ≥ 3.1.7). See `fullFold/hoists/THIRD_PARTY_NOTICES.md`.
