# Results and data format

`raw/` contains the complete precomputed replicate-level output used by the
analysis and figure scripts. Each line begins with `RESULT_JSON:` followed by a
JSON object. The prefix makes it possible to separate records from progress
messages when a run is logged to a terminal.

Every row records its experimental cell and random seed. Extinct populations
are marked with `"extinct": true`; missing outcomes are not imputed. Trait
means refer to surviving adults unless a field states otherwise.

The `learning_schedule` field has two values: `ordered` presents learning
states in a fixed cyclic sequence, whereas `shuffled` randomizes the next
state. The field describes learning order only.

Run:

```bash
python3 analysis/summarize_results.py
```

to regenerate `summary.json` from the raw records. The decoupled inheritance
analysis also writes `decoupled_inheritance_summary.md`.

The raw files correspond to:

- `learning_sequence_control.jsonl`: help-off learning-sequence and
  juvenile-survival controls, plus an own-mother-help reference;
- `routing_benefit_sweep.jsonl`: benefit strength by recipient routing;
- `routing_channel_factorial.jsonl`: routing by benefit channel and helper-cost
  gradient;
- `cost_benefit_map_*.jsonl`: benefit-by-cost grids under two fecundity-return
  functions;
- `clamp_ordering.jsonl`: maturity- and brain-clamp interventions;
- `robustness_controls.jsonl`: transmission-weight and helper-duration controls;
- `decoupled_inheritance.jsonl`: separate transmission weights for `B`, `L`,
  and `S`;
- `knowledge_coupling_sweep.jsonl`: final `L`, `T`, and `B` across
  knowledge-return and innovation settings;
- `run_length_convergence.jsonl`: matched focal populations recorded after
  4,000, 8,000, and 12,000 model-years, including realized maternal age at
  birth and approximate maternal generation intervals along a lineage. The
  latter equal elapsed model-years divided by mean maternal age at birth; they
  are not counts of births, coexisting family lines, or population
  replacements.

The standard analyses contain 6,220 independent 8,000-model-year populations.
The run-length analysis contains 300 additional independent populations, each
run continuously to 12,000 model-years and written as three checkpoint
records. Thus, the archive contains 6,520 independently simulated populations
and 7,120 raw JSONL records.
