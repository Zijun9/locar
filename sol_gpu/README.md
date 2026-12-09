# Sol-phase code (GPU, October 2026)

Code, launchers, setup scripts, figures and result tables from the Sol phase (A100 nodes, fla Triton kernels). They were moved here from the repository root on 2026-11-09, after the last Sol run, so that the root holds the active TPU work. Paths inside the scripts were updated to the new layout but the scripts were not rerun after the move; the checks were static (every file imports, no old paths remain). The scripts assume the repository is checked out at `~/project` on Sol and are run from the repository root, e.g. `python sol_gpu/mechanism/raw_swap.py ...`. Shared modules stay in `lib/` (with the flash-attn stand-in in `lib/shims/`).

Layout (inside sol_gpu/ unless noted):

- lib/ (repository root): shared modules (model loading, benchmark prompts, metrics, hooks); sol_gpu/env.sh puts it and lib/shims on PYTHONPATH
- benchmarks/: scoring and analysis on unmodified CrossCodeEval / RepoBench (section 1)
- mechanism/: decay vs overwrite, state restore, attention blocking, tuned lens (sections 3-5)
- fixes/: refresh, CAD, two-fold evaluation, RepoBench transfer (section 6)
- phase1_controlled/: code and launchers for the controlled insertion test (section 2)
- scripts/: all other launchers and the GPU allocation script gpu_a100x2.sbatch
- setup/: environment, model download, NVIDIA checkpoint conversion (the SDPA stand-in for flash-attn is in lib/shims/)
- figures/: README figures (figures/readme/*.png, relative to sol_gpu/) and the script that makes them, make_readme_figs.py (needs the per-example outputs on Sol)
- results/: result tables per section, split into benchmarks / mechanism / fixes / phase1_controlled / negative
- HANDOFF.md: run details and progress log (meeting notes are in notes/ at the repository root)

Running: on Sol, `source sol_gpu/env.sh` first and run every script from the repo root. Get GPUs with `sbatch sol_gpu/scripts/gpu_a100x2.sbatch`, then `srun --jobid=<J> --overlap -n1 bash sol_gpu/scripts/<launcher>.sh`. Main tables and their scripts:

| table | model runs | table script |
|---|---|---|
| benchmarks/bench_tables.md | scripts/run_bench.sh (map_cceval / map_repobench / nv_transformer / nv_ssm) | python lib/bench_metrics.py |
| benchmarks/bench_rbxfile.md | scripts/run_rbxfile.sh | python benchmarks/analyze_rbxfile.py |
| benchmarks/8b_followups.md | scripts/run_8b.sh | written by hand |
| mechanism/bench_mech.md | scripts/run_raw_mech.sh | python mechanism/analyze_raw_mech.py |
| mechanism/bench_swap.md, bench_joint.md | scripts/run_swap.sh, run_swapsets.sh | python mechanism/analyze_swap.py, analyze_joint.py |
| mechanism/bench_decay_rbfix.md | scripts/run_rawdecay.sh (8B part in run_8b.sh) | written by hand |
| mechanism/bench_rbswap.md | scripts/run_rbswap.sh, run_rbdecay.sh | written by hand |
| mechanism/bench_lens.md | scripts/run_lens.sh | written by hand |
| fixes/bench_fix_pooled.md | scripts/run_refreshgen_dev.sh, run_combo.sh, run_cadgen_name.sh, run_swapped.sh | python fixes/analyze_devpick.py, analyze_pooled.py |
| fixes/bench_rbfix.md | scripts/run_rbfix.sh | written by hand |

Per-example outputs (jsonl) and logs are not in the repo; they are only on Sol under results/bench, bench_fix, bench_mech and controlled (at the repository root of the Sol checkout, outside git), and the table scripts read them. Code that depends on fla (almost every script that runs a model) only works on a GPU node; on a CPU node the import fails.

The table column paths are relative to sol_gpu/results/; script paths are relative to sol_gpu/.
