Deep-selector re-run for the BMC Bioinformatics revision
=========================================================
Files (put all in the repository folder, next to pipeline.py and methods.py of release v1.1.0):
  rev_data.py, rev_analyses.py, rev_deep.py, rev_figures.py

Data folder (export OAC_DATA=/path/to/data): the eight GEO files of the release README, plus
  GSE114007-GPL11154_series_matrix.txt.gz, GSE114007-GPL18573_series_matrix.txt.gz   (GEO > GSE114007 > Series Matrix)
  GSE117999_series_matrix.txt.gz                                                      (GEO > GSE117999 > Series Matrix)
  GPL96.annot.gz, GPL570.annot.gz   (only needed to repeat rev_analyses.step_probes)

1. pip install -r requirements.txt            (pinned versions; PyTorch 2.14.1)
2. python rev_deep.py --steps check           must print  identical to methods.py: {'dfs': True, 'persist': True, 'cada': True}
3. python rev_deep.py --fast                  about 2-3 min on CPU; every step must end with "done"
4. python rev_deep.py                         full run -> results_deep/*.json   (use a GPU; can be split: --steps synth,scen,lam  then  --steps transfer,loco,sex)
5. python rev_figures.py results results_deep .      redraws Figures 2-4 with the deep selectors included

What each step answers
  synth     Tables S1-S3 with replicate values and t-based intervals                         (R1 minor 8)
  scen      DFS-AE / PERSIST / CADA-AE under heterogeneous, bidirectional, correlated signals (R1 major 10, R2-2)
  lam       gate penalty 1e-4, 5e-4, 2e-3; gate distributions; loss curves                    (R1 major 11, R2-3)
  transfer  10 seeds on real data, ranking stability, model-transfer AUC                      (R1 major 5, 11)
  loco      DFS-AE on both source cohorts; XC-CADA-AE and v2 with 10 seeds                    (R1 major 6, 8)
  sex       CADA-AE with recorded sex, with and without the adversarial term; latent probe    (R1 major 12)
Not covered (decide whether to add): loss curves for the XC-CADA-AE variants; PERSIST on real data.
