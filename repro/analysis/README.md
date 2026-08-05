# Analysis scripts

All commands are run from the repository root.

| Script | Purpose | Raw output |
|---|---|---|
| `verify_noncircular.py` | Determinism and forbidden-edge checks | terminal only |
| `learning_sequence_control.py` | Help-off controls | `learning_sequence_control.jsonl` |
| `routing_benefit_sweep.py` | Recipient routing × fecundity benefit | `routing_benefit_sweep.jsonl` |
| `routing_channel_factorial.py` | Routing × benefit channel; cost gradient | `routing_channel_factorial.jsonl` |
| `cost_benefit_map.py` | Benefit × cost grid for one return form | `cost_benefit_map_*.jsonl` |
| `clamp_ordering.py` | Maturity- and brain-clamp interventions | `clamp_ordering.jsonl` |
| `robustness_controls.py` | Transmission and helper-window controls | `robustness_controls.jsonl` |
| `decoupled_inheritance.py` | Trait-specific transmission weights | `decoupled_inheritance.jsonl` |
| `knowledge_coupling_sweep.py` | Knowledge-return sensitivity | `knowledge_coupling_sweep.jsonl` |
| `run_length_convergence.py` | Matched focal analysis at 4,000, 8,000, and 12,000 model-years, with maternal-age and lineage-interval diagnostics | `run_length_convergence.jsonl` |
| `summarize_results.py` | Aggregate raw records | `results/summary.json` |
| `make_cost_benefit_figure.py` | Plot both cost–benefit maps | `figures/cost_benefit_map.png` |

The principal routing, channel, clamp, and trait-specific transmission analyses
use 100 independent seeds per condition. Broad sensitivity analyses use 30.
The run-length analysis uses 50 matched seeds for each condition (no help, pooled, or own-mother) and learning
schedule and follows each population once to 12,000 model-years, so the earlier
checkpoints are exact prefixes. Simulation scripts accept `--workers` and,
where applicable, seed and duration arguments. Run
`python3 analysis/<script>.py --help` for the complete command-line interface.

One model-year is one execution of the model's annual event cycle. It is the
internal unit for aging and annual hazards, not a calibrated estimate of
archaeological or historical calendar time.
