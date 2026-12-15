# Inverse design of bioceramics by machine learning

Code and data. Gradient-boosting and random-forest models trained on 1,721
oxygen-bearing Materials Project compounds predict Young's modulus, hardness and volume per
atom, and a genetic algorithm uses them to search oxide formulas for enamel, dentin and
Ti-6Al-4V implant targets. The workflow also runs in the browser at
https://material-hub.github.io/bioceramics.

<p align="center">
<a href="https://material-hub.github.io/bioceramics"><b>Open the web app</b></a> &nbsp;|&nbsp;
<a href="https://msehabibur.github.io/inverse_design_bioceramic/"><b>Project page</b></a>
</p>

<p align="center">
  <a href="docs/parts/a_data.gif"><b>a Data</b></a> &nbsp;|&nbsp;
  <a href="docs/parts/b_model.gif"><b>b Model</b></a> &nbsp;|&nbsp;
  <a href="docs/parts/c_search.gif"><b>c Search</b></a> &nbsp;|&nbsp;
  <a href="docs/parts/d_candidates.gif"><b>d Candidates</b></a> &nbsp;|&nbsp;
  <a href="docs/parts/e_dentin_floor.gif"><b>e Dentin floor</b></a> &nbsp;|&nbsp;
  <a href="docs/parts/f_mixtures.gif"><b>f Mixtures</b></a>
</p>

<p align="center"><img src="docs/animation.gif" width="100%" alt="Six panels: training data, held-out modulus, genetic-algorithm search, candidates with intervals, lowest dentin formulas, soluble volume of the dentin mixtures"></p>

(a) The 1,721 oxygen-bearing Materials Project compounds, the 531 of the dentin pool and the
three targets. (b) Out-of-fold modulus with chemical-system folds and predicted density and
volume per atom: mean absolute error 38.5 GPa, and 49.7 GPa for the dentin model. (c) Running
best objective of five enamel seeds, with the last improvement at generation 12. (d) Predicted
modulus and 90% interval of the 15 candidates of each target. (e) The 50 lowest of the 17,798
reachable dentin formulas; the lowest is 39.6 GPa, and only the first two intervals include
20 GPa. (f) Potentially soluble volume fraction of the competing-phase mixture of each dentin
candidate, median 0.80.

## Main numbers

- Modulus error under cross-validation grouped by chemical system, with the structural inputs
  predicted as in the search: 38.5 GPa for the enamel and implant model and 49.7 GPa for the
  dentin model.
- Lowest objective values: 0.09 for enamel, 0.80 for dentin and 0.01 for the implant target.
  A random search with the same budget did better in 2 of 10 campaigns for enamel, by a very
  small margin in all 10 for the implant target, and in none for dentin.
- The phase mixtures listed for each candidate are the competing phases on each force field's
  hull, and their moduli are mixing-model estimates.

## Run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r 05_config_envs/requirements.txt

python 02_scripts/pipeline/train.py                # enamel and implant models
python 02_scripts/pipeline/inverse_ga.py           # enamel
python 02_scripts/pipeline/inverse_ga_implant.py   # implant
python 02_scripts/pipeline/train_dentin.py         # dentin models
python 02_scripts/pipeline/inverse_ga_dentin.py    # dentin
python 02_scripts/analysis/revision_validation.py  # grouped validation and intervals
python 02_scripts/analysis/revision_protocols.py
python 02_scripts/analysis/revision_audit_v2.py    # nested and low-modulus coverage
```

Scripts find the repository root through `02_scripts/paths.py`. Scripts that query the
Materials Project read an API key from `01_data/mp_key.txt`, which you add yourself.
`MANIFEST.md` names the script and data file behind every table and figure.

## Tests

```bash
pip install -r 05_config_envs/requirements-dev.txt
pytest
```

The tests check the training tables, the formula decoder, that the released models
reproduce the candidate tables, and the numbers above. GitHub Actions runs them on every
push.

## Force-field checkpoints

CHGNet v0.3.0, MACE-MP medium MPA-0, MatterSim v1.0.0-5M, SevenNet
`SevenNetCalculator("7net-omni-i12", modal="mpa")`, and M3GNet
`materialyze/M3GNet-PES-MatPES-PBE-2025.2` at Hugging Face revision
`8414b23e68b173d6e36271e4366ee3717364051c` (matgl 3.0.5,
`PESCalculator(..., stress_unit="eV/A3")`). Pin this M3GNet revision, since the model now
published under that name is a later retraining.

## License

MIT. If you use the code or data, please cite it (see `CITATION.cff`).
