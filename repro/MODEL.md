# Model specification

## Scope

This repository implements an age- and family-structured individual-based
model with overlapping generations. It tests a specific possibility:
production by older juveniles can improve the survival of younger dependents
or increase their mother's fecundity, thereby altering selection on age at
maturity.

The model is a demonstration of mechanism, not a calibrated reconstruction of
a particular population or fossil lineage.

## State variables

Each individual has:

- `B`: brain size and knowledge capacity;
- `L`: age at maturity and the duration of the juvenile learning window;
- `S`: probability of social rather than asocial learning;
- age, deme, unique identity, and maternal identity;
- a vector of learned skills whose summed value cannot exceed `B`.

The population also has a technology frontier `T`, defined as the number of
skill states currently available to learn.

## Annual event order

Each model-year applies the same sequence:

1. Juveniles acquire knowledge through social or asocial learning.
2. Post-independence juveniles produce help.
3. Help is routed either within the helper's maternal family or across its deme.
4. Juvenile and adult survival are evaluated.
5. Surviving adults reproduce.
6. Individuals age and may migrate.
7. The technology frontier advances if enough adults master the current
   frontier.

A model-year is therefore one execution of this annual event cycle, including
aging every survivor by one unit. It provides a consistent internal clock for
age-specific behavior and overlapping reproduction. Because the demographic,
help, and mutation parameters are mechanism-testing values rather than an
empirical calibration, a model-year should not be read as an estimate of one
year of archaeological or historical time.

Extinction is absorbing. Every random choice is made through one seeded NumPy
random-number generator, so a run is deterministic for a fixed seed and fixed
parameter set.

## Permitted causal links

The implementation intentionally restricts direct effects:

- `L` sets the number of juvenile learning years.
- `B` sets knowledge capacity.
- `T` alters the potential fitness return to knowledge.
- Juvenile help can change dependent survival or maternal fecundity.

Help never directly changes `B`, `L`, `S`, `T`, or the learning equations.
Changes in those variables must emerge from differential survival and
reproduction. `analysis/verify_noncircular.py` checks determinism, help-off
neutrality, and isolation of the technology ratchet.

## Juvenile help

A juvenile becomes a potential producer at `help_indep` and remains one until
maturity. With `help_prod_saturate=True`, annual production approaches a
plateau:

```text
production = help_prod_coef × (1 − exp(−producer_years / help_prod_tau))
```

With `help_kin=True`, help is grouped by maternal identity. Dependent siblings
share the family pool, and the corresponding mother receives the fecundity
benefit. With `help_kin=False`, the same production is pooled across a deme.

The default compounding return multiplies maternal fecundity by:

```text
1 + help_fec_coef × maternal_help
```

The alternative saturating return uses:

```text
1 + help_fec_coef × (1 − exp(−maternal_help))
```

Both are bounded by `help_max_fec`.

## Trait transmission

At the baseline `maternal_inheritance_weight=1.0`, offspring receive maternal
trait values apart from mutation. At `0.5`, an offspring receives the average
of its mother's value and the value of a randomly sampled reproductive adult
in the same deme.

This averaging treatment is blending inheritance. It is not a coefficient of
genetic relatedness and does not implement Mendelian alleles, recombination,
segregation variance, stable parental pairs, or pedigrees. Trait-specific
weights permit separate treatments for `B`, `L`, and `S`.

Because averaging compresses phenotypic variance, the model cannot establish
whether brain expansion would occur under Mendelian sexual inheritance. The
decoupled-inheritance analysis localizes sensitivity to trait-transmission
fidelity without converting the model into a quantitative-genetic or
gene–culture model.

## Outputs

`childhood_first.model.run()` returns final population and trait summaries,
the technology trajectory, and diagnostic totals for realized production,
survival help, helper cost, maternal help, expected birth gain, and births. It
also returns the realized mean maternal age at birth. Dividing elapsed
model-years by this maternal generation interval approximates the number of
mother-to-offspring intervals along a lineage. It is not a count of births,
coexisting family lines, whole-population replacements, or replicates. These
are diagnostics only and do not alter survival, reproduction, or trait
transmission. The analysis scripts add each analysis condition and seed to
their JSONL records.

See `childhood_first/model.py` for all parameter defaults and `results/README.md`
for the raw-data format.
