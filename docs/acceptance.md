# Release checks

Run the CPU suite from the repository root with the analysis dependencies installed.

```bash
python -B -m unittest discover -s tests -v
python -B scripts/check_release.py --history
python -B figures/render.py --out ../paper-figures
```

The tests cover four-action supply, Policy ties, uniform and dynamic sampling, reward assignment, Dr. GRPO action masking, R5 state inheritance, native triggers, observation budgets, outcome projection, fixed-prefix metrics, per-view alias counting and end-to-end offline rule and semantic score projection. The paper aggregation code was also run locally against the sealed verdicts. All 12,312 external model/mask/metric/view or MATH-stratum cells matched their frozen correct, wrong, unresolved and denominator counts. The eight public masks were compared by physical and alias identities. The 68 ScafRSI exact-panel entries cover 66 winning checkpoints and two shared references.

The figure renderer uses only public aggregate files. The source and history check validates reachable trees, the checksum manifest, links, file types, input metadata and common sensitive literals. Code and launcher checks were performed on CPU. Full GPU training, fresh inference, Docker host isolation, archived CUDA builds and provider adjudication require their respective deployment environments. No new run was used to populate the result tables.

The CPU acceptance environment used Python 3.11.14, NumPy 2.3.5, Matplotlib 3.10.8, PyTorch 2.11.0.dev20260126+cu128 (CUDA hidden), Math-Verify 0.9.0 and SymPy 1.14.0. Public CLI argument parsing was checked separately from the hardware-specific execution paths. Recreating a CUDA installation from the archived wheelhouse is a separate hardware qualification.
