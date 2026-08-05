# Juvenile help can drive childhood extension before brain expansion: an agent-based model of human life history

**Reproducibility repository for an evolutionary model of juvenile help,
delayed maturity, and brain expansion**

Could prolonged childhood evolve before a large brain? This repository tests
one mechanism: older juveniles can help their mother support overlapping
dependents, creating a direct fitness return to a longer juvenile period.
Additional learning time may then permit technology and brain size to change.

The repository is complete on its own. It includes the model, every analysis
script, precomputed replicate-level data, figure code, documentation, citation
metadata, and a one-command reproduction workflow.

## What the model does

The simulation is an age- and family-structured individual-based model with
overlapping generations. Individuals carry three evolvable traits:

- brain size and knowledge capacity (`B`);
- age at maturity and juvenile learning time (`L`);
- reliance on social learning (`S`).

Older juveniles may become net producers before maturity. Their help is routed
either to their own maternal family or pooled across a deme, and it can affect
younger-dependent survival or maternal fecundity. Help never directly changes
`B`, `L`, `S`, technology, or the learning equations. Evolutionary responses
must arise through differential survival and reproduction.

The model specification, event order, causal restrictions, equations, and
inheritance limitations are documented in [MODEL.md](MODEL.md).

## Repository structure

```text
childhood_first/   model implementation and public Python interface
analysis/          simulation, verification, aggregation, and plotting scripts
results/raw/       complete replicate-level JSONL records
figures/           figure generators, PNG previews, and vector PDF artwork
MODEL.md           scientific and computational model specification
REFERENCES.md      full references for prior scientific models and evidence
CITATION.cff       machine-readable software citation
pyproject.toml     installable Python-package metadata
run_all.sh         complete reproduction workflow
```

## Requirements

- Python 3.11 or newer
- NumPy 2.3.5
- Matplotlib 3.10.8

Create an isolated environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
```

## Quick verification

From the repository root:

```bash
python3 analysis/verify_noncircular.py
```

This checks:

- deterministic repetition of complete recorded trajectories;
- exact trajectory neutrality when both help channels are disabled;
- isolation of the technology-ratchet switch;
- a basic response to own-mother fecundity help.

To regenerate summaries and figures from the included raw data without
rerunning the simulations:

```bash
python3 analysis/summarize_results.py
python3 figures/make_figures.py all
python3 analysis/make_cost_benefit_figure.py
```

The figure scripts write both PNG previews and font-embedded vector PDFs.

## Complete reproduction

```bash
./run_all.sh
```

The full workflow executes 6,520 independent populations: 6,220 standard
8,000-model-year runs and 300 focal runs continued to 12,000 model-years, with
matched 4,000-, 8,000-, and 12,000-model-year checkpoints. Principal analyses
use 100 seeds per condition, broad sensitivity analyses use 30, and the
matched-horizon analysis uses 50. The workflow then regenerates the summary and
figures. It is computationally intensive. Eight worker processes are used by default; change
the worker count with, for example:

```bash
WORKERS=4 ./run_all.sh
```

Every stochastic run has an explicit seed. The scripts overwrite the
corresponding files in `results/raw/` only after completing their assigned
runs.

Individual commands and outputs are listed in
[analysis/README.md](analysis/README.md). The included raw-data format is
described in [results/README.md](results/README.md).

## Minimal Python example

```python
from childhood_first import ModelParameters, run

parameters = ModelParameters(
    help_fec_coef=4.0,
    help_kin=True,
    help_cost_coef=0.02,
)

result = run(
    learning_schedule="ordered",
    seed=5000,
    years=1000,
    params=parameters,
)

print(result["mean_L_adult"], result["T_final"], result["mean_B"])
```

`learning_schedule="ordered"` presents learning states in a fixed cyclic order.
`learning_schedule="shuffled"` randomizes the next state. This manipulation
changes the learning sequence; it is not a model of resource scarcity or
environmental risk.

## Interpretation boundaries

- Parameter values are mechanism-testing settings, not estimates calibrated to
  a specific population.
- The maternal transmission weight is not genetic relatedness.
- A weight of `0.5` averages two phenotypic values and therefore implements
  blending inheritance, not Mendelian sexual inheritance.
- The model can test sensitivity to trait-transmission fidelity, but it cannot
  determine whether brain expansion would occur under a full
  quantitative-genetic or gene–culture model.
- Final `L`, `T`, and `B` associations are descriptive unless an analysis
  explicitly intervenes with a trait clamp.
- A model-year is one execution of the annual event cycle: learning, helping,
  survival, reproduction, aging, migration, and possible technology advance.
  It is year-like for internal age accounting but is not calibrated to
  archaeological or historical calendar time. The model has overlapping
  generations. A replicate is one independent simulated population, and
  population size is the number alive concurrently; neither is a generation
  count. Dividing elapsed
  model-years by mean maternal age at birth gives an approximate number of
  mother-to-offspring intervals along a lineage—not the number of births,
  coexisting family lines, or population replacements. Technology and brain
  endpoints are not labeled equilibria.

## Scientific provenance

The learning, knowledge-capacity, and cumulative-culture components build on a
published cultural-brain model. The juvenile-production and family-demography
components are motivated by published work on juvenile help, pooled energy,
and cooperative breeding. Complete author lists, titles, venues, page ranges,
and DOI links are given in [REFERENCES.md](REFERENCES.md); shorthand author
labels are not used as parameter or mechanism names.

## Citation and license

Citation metadata are provided in [CITATION.cff](CITATION.cff). Code is
licensed under the MIT License. Included data and documentation are licensed
under CC BY 4.0; see [LICENSE](LICENSE).
