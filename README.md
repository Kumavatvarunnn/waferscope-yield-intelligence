# WaferScope: Wafer Map Defect Classification and Yield Analysis in Python

[![CI](https://github.com/Kumavatvarunnn/waferscope-yield-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Kumavatvarunnn/waferscope-yield-intelligence/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Kumavatvarunnn/waferscope-yield-intelligence)

WaferScope is an interactive workbench for semiconductor yield engineering. It recognises defect
patterns on wafer maps, shows which patterns cost the most dies, monitors a process with control
charts, and ranks the process steps that go with a defect.

![WaferScope overview page: lot control chart, stacked wafer map and defect pattern counts](docs/images/overview.png)

*Screenshot: built-in synthetic data.*

## Results on WM-811K

The classifier was tested on **43,789 real wafers from 2,691 lots it had never seen**.

| | Score |
|---|---|
| **Macro-F1** (all nine classes count equally) | **0.866** (95% interval 0.855 to 0.876) |
| Balanced accuracy | 0.911 |
| Accuracy | 0.964, but always answering "none" already gives 0.854 |

| Class | Precision | Recall | F1 | Test wafers |
|---|---:|---:|---:|---:|
| Near-full | 1.000 | 0.976 | 0.988 | 41 |
| none | 0.996 | 0.970 | 0.983 | 37,410 |
| Edge-Ring | 0.979 | 0.984 | 0.982 | 2,439 |
| Donut | 0.860 | 0.939 | 0.898 | 196 |
| Center | 0.849 | 0.950 | 0.897 | 1,104 |
| Random | 0.886 | 0.835 | 0.860 | 176 |
| Edge-Loc | 0.703 | 0.903 | 0.791 | 1,293 |
| Scratch | 0.635 | 0.796 | 0.707 | 289 |
| Loc | 0.590 | 0.842 | 0.693 | 841 |

What the experiment showed:

- **Loc and Scratch are the weak classes.** Most false alarms are pattern-free wafers with a faint
  cluster. At this setting the model finds 84% of Loc wafers, but only 59% of its Loc calls are
  right.
- **Lot leakage did not matter here.** A random wafer split scored 0.863, about the same as holding
  out whole lots. The lot split stays the headline because it matches real use.
- **A change of class mix matters a lot.** On the Training/Test split published with the dataset,
  the score falls to **0.735**. That training part holds 32% patterned wafers and its test part
  only 7%.

Full numbers: [`reports/wm811k_metrics.json`](reports/wm811k_metrics.json). The dataset is not
included; see [how to get it](docs/DATASET.md).

## Quick start

```bash
git clone https://github.com/Kumavatvarunnn/waferscope-yield-intelligence.git
cd waferscope-yield-intelligence
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
waferscope app
```

Open <http://127.0.0.1:8050>. No download is needed: the app starts with synthetic data. The
Codespaces badge above runs the same app in your browser.

To repeat the experiment on real wafers, follow [docs/DATASET.md](docs/DATASET.md). It took about
four minutes on four CPU cores.

## What you can do with it

| Page | Use |
|---|---|
| Wafer explorer | Browse wafers, find those where model and label disagree, list similar wafers |
| Defect classifier | Class-wise scores, confusion matrix, automatic decisions versus manual review |
| Yield and Pareto | Yield loss by pattern; Poisson, Murphy and negative binomial yield models |
| Process control | Individuals, EWMA, X-bar/S and Laney p′ charts; Nelson rules; Cp, Cpk, Pp, Ppk |
| Process variation | Variance components, tool commonality, confounding check |

### Finding a suspect tool without being fooled

WM-811K has no tool or measurement data, so WaferScope simulates a small fab with **planted
problems**. One is a decoy: the harmless scanner LITHO-2 handles most lots of the faulty etcher
ETCH-3.

| Step | p-value, looked at alone | p-value, adjusted for other steps |
|---|---:|---:|
| Etch (the planted cause) | < 0.001 | 0.013 |
| Litho (the decoy) | 0.011 | 0.63 |

Looked at alone, the innocent tool seems guilty. Adjusting for the other steps clears it. The
method also has a blind spot: it misses a planted deposition fault that lasted only 12 lots, which
the EWMA chart does flag.

![Process variation page: ranked process steps, tool comparison and confounding matrix](docs/images/variation.png)

## Real or synthetic?

Every panel in the app carries one of these labels.

| Label | Meaning |
|---|---|
| Real data | Observed in WM-811K |
| Synthetic data | Made by the generator, not a fab measurement |
| Calculated | Computed by a stated formula |
| Model prediction | Classifier output, which can be wrong |
| Hypothesis | An idea to test, not an established cause |

Wafer maps, labels and the classifier results above are real. **All process data, tools, spec
limits and planted faults are synthetic.**

## How it works

```mermaid
flowchart LR
    A["WM-811K wafer maps<br/>(real)"] --> C["63 features<br/>per wafer"]
    B["Synthetic fab<br/>(tools, metrology, maps)"] --> C
    C --> D["Classifier<br/>split by lot"]
    B --> E["SPC and<br/>variation analysis"]
    D --> F["Plotly Dash app"]
    E --> F
    D --> G["Yield models<br/>and Pareto"]
    G --> F
```

- [Architecture](docs/ARCHITECTURE.md): modules, data flow and design decisions
- [Methods](docs/METHODS.md): formulas, assumptions and references
- [Dataset](docs/DATASET.md): contents, licence and known problems of WM-811K

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The 80 tests check the statistics against published constants and simulations with known answers.
They also check that no lot is shared between training and test data, that a pickle containing code
is refused, and that every app page renders.

## Limitations

- No fab has used this tool, and no yield improvement is claimed.
- SPC and tool analysis were only tested on synthetic data.
- Labels are expert opinions about map shape. They are not confirmed causes.
- Each wafer gets one class. Mixed patterns and new defect types are not handled.
- Tool ranking shows association. A cause needs a controlled experiment such as a split lot.
- Only feature-based models were tried. A neural network may do better on Loc and Scratch.

## Contributing and citing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). To cite the project,
use the *Cite this repository* button. The code is under the [MIT licence](LICENSE).
The bundled Source Sans 3 font is under the SIL Open Font License.

Dataset reference: M.-J. Wu, J.-S. R. Jang and J.-L. Chen, "Wafer Map Failure Pattern Recognition
and Similarity Ranking for Large-Scale Data Sets," *IEEE Transactions on Semiconductor
Manufacturing*, 28(1), 2015.
