# Methods

Formulas, assumptions and known weak points of each analysis.

## Features

Coordinates are scaled so that the wafer edge is at radius 1. Die grids differ between products,
and this makes them comparable.

| Group | Count | What it captures |
|---|---|---|
| Failure fraction | 1 | Overall loss |
| Ring failure rate | 10 | Center, Donut and Edge-Ring patterns |
| Edge sectors, sorted | 12 | Local versus complete edge loss, regardless of orientation |
| Radon-style projections | 31 | Mean, spread and peak of failure rate along lines at 18 angles |
| Largest cluster and adjacency | 9 | Size, shape, position, and how often failures touch |

The families follow Wu, Jang and Chen (2015). The implementation is original.

## Classification

- Candidates: majority class, logistic regression, random forest, histogram gradient boosting.
- Selection: macro-F1 from lot-grouped cross-validation on training lots only.
- Imbalance: class weights, plus a cap on pattern-free wafers in **training**. The test mix is
  never changed.
- Main metric: macro-F1, the unweighted mean of class F1 scores. Accuracy looks high even for a
  model that ignores rare defects.
- Interval: 500 bootstrap resamples of whole lots. It covers test sampling only, not retraining.

## Yield

| Model | Formula | Assumption |
|---|---|---|
| Poisson | `Y = exp(-AD)` | Defects are independent and uniform |
| Murphy | `Y = ((1 - exp(-AD)) / AD)^2` | Density varies between wafers (triangular) |
| Negative binomial | `Y = (1 + AD/α)^(-α)` | Density varies (gamma); small `α` means clustering |

One average yield cannot separate these models. WaferScope therefore groups `s × s` neighbouring
dies into imaginary larger dies and fits the curve of yield against area. Area is in units of one
die, because WM-811K gives no physical die size.

**Loss Pareto.** The baseline is the die-failure rate of pattern-free wafers. Extra failures on a
patterned wafer are booked to its pattern. This is bookkeeping and does not identify a cause.

## Process control

- **Individuals chart of lot means:** sigma from the average moving range, divided by 1.128.
- **X-bar and S:** limits from within-lot spread. Natural lot-to-lot variation triggers it often,
  which is why it is not the default.
- **EWMA:** `z = λx + (1-λ)z`, with λ = 0.2 and 3-sigma limits. It reacts to small lasting shifts.
- **Laney p′ chart:** widens binomial limits by the observed between-lot spread, because clustered
  die failures break the binomial assumption.
- **Run rules:** Nelson rules 1, 2, 3, 5 and 6. More rules catch shifts sooner and give more false
  alarms.
- **Capability:** Cp and Cpk use within-lot sigma, Pp and Ppk use overall sigma. Neither means
  much for an unstable process.

Limits come from the first lots only and are then frozen, so a later drift cannot widen them.

## Process variation

- **Variance components:** balanced nested random-effects ANOVA (lot, wafer, site).
- **Tool commonality, one step at a time:** Kruskal-Wallis test on lot values.
- **Tool commonality, adjusted:** linear model with all steps. The p-value comes from permuting
  reduced-model residuals (Freedman-Lane).
- **Multiple comparisons:** Benjamini-Hochberg q-values.
- **Confounding check:** Cramér's V between the tool choices at each pair of steps.

All of this measures association. It can rank suspects. Proving a cause needs a controlled
experiment, such as splitting a lot across two tools.

## References

1. M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity
   Ranking for Large-Scale Data Sets," *IEEE Trans. Semicond. Manuf.*, 28(1), 2015.
   [doi:10.1109/TSM.2014.2364237](https://doi.org/10.1109/TSM.2014.2364237)
2. D. C. Montgomery, *Introduction to Statistical Quality Control*, Wiley.
3. J. A. Cunningham, "The use and evaluation of yield models in integrated circuit manufacturing,"
   *IEEE Trans. Semicond. Manuf.*, 3(2), 1990.
4. D. B. Laney, "Improved control charts for attributes," *Quality Engineering*, 14(4), 2002.
5. D. Freedman, D. Lane, "A nonstochastic interpretation of reported significance levels,"
   *J. Business & Economic Statistics*, 1(4), 1983.
