# What Does Skill Lift Actually Measure?

Research artifacts for the source audit and noise-aware reanalysis of SkillsBench by Haozhe Zhang and Zhen Long.

**Preprint:** [arXiv:2611.33943 (v2)](https://arxiv.org/abs/2611.33943) · DOI: [`10.48550/arXiv.2611.33943`](https://doi.org/10.48550/arXiv.2611.33943)

- [Short paper PDF](paper/main.pdf), [full paper PDF](paper/main_full.pdf), [Overleaf source ZIP](paper/overleaf-source.zip), and [arXiv submission ZIP](paper/arxiv-source.zip).
- `data/provenance_tables/` contains the normalized trial and cell tables, model features, and selected audit evidence.
- `reanalysis/results/` contains the frozen statistical outputs, the task tests, the held-out score records, and the reviewed three-task summary.
- `artifacts/` and `docs/section3/` contain controlled-check records, proposed instruction patches, and source evidence. The patches are proposals for future agent experiments.

## Key findings (arXiv v2)

All primary statistics below analyze `8,769` paired trials across `1,531` paired `(configuration, task)` cells and `83` observable tasks under the timeout-as-failure convention (`1,029` unscored in-repo `v1.1` timeouts scored as `0`):

- **Source-code audit:** Two controlled-verified grader dependencies (`earthquake-plate-calculation`, `protein-expression-analysis`) and one source-identified operational-definition gap (`flood-risk-analysis`) average `+68.4 pp` and account for `17%` of summed lift (`4%` of cells); excluding them lowers cell-weighted mean lift from `17.6` to `15.3 pp`. Four tasks also retain placeholder skill directories (`53` files, `~584 KiB`), and OpenHands injects `48` built-in skills in `155/184` audited with-skill trajectories (`4/6` no-skill).
- **Noise-aware loss reanalysis:** Across all `83` observable tasks (`10%` BH-FDR, `100,000` within-cell permutations), `30` tasks are significantly positive and `0` are significantly negative. Apparent-loss cells remain negative on held-out trials (`-6.9 pp`, `95% CI [-12.9, -0.7]`), indicating real negative effects exist, but `60%` of cells have zero baseline and `<=3` runs per condition only detect per-task losses above roughly `24–30 pp`, so raw loss counts cannot identify harmed tasks.
- **Skill-gating evaluation trap:** Baseline-conditioned gates appear to gain `1.7–2.8 pp` in offline log replay, yet still gain `3.5–6.1 pp` after permuting condition labels, and show no significant held-out improvement (all upper bounds `<1 pp`; baseline-only RF `-1.43 pp` and Best-of-two `-1.65 pp` incur significant held-out losses). Under task-grouped CV, static package descriptors add no cross-task loss-detection AUC beyond baseline and harness (`0.548` vs `0.570` on `r_0 > 0`).

## Reproduce the statistical analysis

Use Python 3.10 or later. The environment for the frozen outputs is recorded in [the analysis manifest](reanalysis/MANIFEST.json). Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -B reanalysis/check_inputs.py .
python -B reanalysis/skillgate_checks.py . outputs/reproduction base
python -B reanalysis/skillgate_checks.py . outputs/reproduction exact
python -B reanalysis/skillgate_checks.py . outputs/reproduction tasks 100000
python -B reanalysis/skillgate_checks.py . outputs/reproduction seeds 8
python -B reanalysis/skillgate_checks.py . outputs/reproduction null 60
python -B reanalysis/skillgate_checks.py . outputs/reproduction split 60
```

Check that all six commands succeeded and that the output directory contains six JSON files, `task_tests.csv`, and `split_records_forest_policies.csv.gz`. The archived task table contains 83 rows and the forest score table contains 86,880 records. `compare_runs.py` reports differences for files present on both sides. Its exit code alone does not establish complete coverage, and software environments can differ in their last floating-point digits.

To regenerate the figures from the frozen results, run `python -B reanalysis/make_figures.py reanalysis/results outputs/figures`. The generated task figure uses the same data and groups as the paper. The paper version adjusts the axis tick layout. The three-task classification in `reanalysis/results/section3_revision.json` supersedes the historical five-candidate grouping preserved in the frozen inputs and statistical outputs.

## Evidence scope

The statistical analysis starts from the included normalized tables under the primary v3 accounting convention, which scores the 1,029 unscored second-export timeout runs on audited repository tasks as 0 (failure); Section IV-F of the paper reports the sensitivity check that excludes those unscored timeouts instead. The controlled-check helper requires the external SkillsBench task files at the revision identified in [the source manifest](data/provenance_tables/A01/source_manifest.json). The catalog and leakage counts rely on upstream review exports. Those exports and raw trajectories are external dependencies.

The [license](LICENSE) covers the project software under its original terms. Upstream materials retain their own terms and attribution.

## Citation

```bibtex
@article{zhang2026skillsbench,
  title={What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench},
  author={Zhang, Haozhe and Long, Zhen},
  journal={arXiv preprint arXiv:2611.33943},
  year={2026},
  url={https://arxiv.org/abs/2611.33943}
}
```
