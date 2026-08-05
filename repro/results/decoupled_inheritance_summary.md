# Decoupled-inheritance sensitivity analysis

The maternal weight is a trait-transmission parameter, not a coefficient of genetic relatedness. A weight of 0.5 averages the mother's trait value with that of one sampled same-deme reproductive adult at each birth. This is blending inheritance: it does not implement alleles, recombination, segregation variance, a persistent co-parent, or a sexual pedigree.

Values are medians [interquartile range] across independent populations. Δ columns are paired median differences from `all_maternal` using the same random seeds.

| Learning schedule | Mode (B/L/S maternal weights) | L | ΔL | T | ΔT | B | ΔB | Extinct |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ordered | all_maternal (1.0/1.0/1.0) | 8.05 [7.97, 8.14] | +0.00 | 12.00 [12.00, 12.00] | +0.00 | 5.37 [5.21, 5.65] | +0.00 | 0/100 |
| ordered | all_mixed (0.5/0.5/0.5) | 4.55 [4.53, 4.58] | -3.49 | 6.00 [6.00, 6.00] | -6.00 | 4.99 [4.97, 5.03] | -0.40 | 0/100 |
| ordered | L_maternal_only (0.5/1.0/0.5) | 8.11 [8.06, 8.19] | +0.06 | 11.00 [11.00, 11.00] | -1.00 | 4.99 [4.98, 5.02] | -0.39 | 0/100 |
| ordered | B_maternal_only (1.0/0.5/0.5) | 4.55 [4.53, 4.58] | -3.49 | 6.00 [6.00, 6.00] | -6.00 | 4.73 [4.50, 5.03] | -0.71 | 0/100 |
| shuffled | all_maternal (1.0/1.0/1.0) | 7.01 [6.78, 7.16] | +0.00 | 8.00 [6.00, 8.00] | +0.00 | 20.47 [18.29, 22.56] | +0.00 | 0/100 |
| shuffled | all_mixed (0.5/0.5/0.5) | 4.25 [4.16, 4.35] | -2.76 | 5.00 [5.00, 5.00] | -3.00 | 5.04 [5.01, 5.06] | -15.43 | 0/100 |
| shuffled | L_maternal_only (0.5/1.0/0.5) | 7.33 [7.22, 7.48] | +0.40 | 6.00 [6.00, 6.00] | -2.00 | 5.08 [5.06, 5.11] | -15.38 | 0/100 |
| shuffled | B_maternal_only (1.0/0.5/0.5) | 4.54 [4.50, 4.57] | -2.47 | 5.00 [5.00, 6.00] | -2.00 | 11.45 [10.07, 12.38] | -8.63 | 0/100 |

Interpretation rule: `L_maternal_only` directly tests whether high-fidelity transmission of maturity timing is sufficient when B and S use 0.5 mixing. `B_maternal_only` is the converse specificity control. Results localize the model's transmission requirement; they do not turn the proxy into a genetic or gene–culture coevolution model.
