# Architecture

WaferScope is one Python package with four layers. Each layer only calls the ones below it, so
the statistics and the classifier can be used and tested without the web app.

```mermaid
flowchart TB
    subgraph Sources
        W["WM-811K file<br/>(real, downloaded by the user)"]
        G["Synthetic generators<br/>(wafers, tools, metrology)"]
    end
    W --> L["data/wm811k.py<br/>safe loader and validation"]
    G --> S["data/synthetic_*.py"]
    L --> P["pipeline.py<br/>experiments and workspaces"]
    S --> P
    P --> F["ml/features.py<br/>63 features per wafer"]
    F --> T["ml/train.py<br/>lot split, model choice, metrics"]
    P --> A["analytics/<br/>yields, spc, variation"]
    T --> R["reports/*.json<br/>committed metrics"]
    T --> D["app/<br/>Plotly Dash"]
    A --> D
    R --> D
```

## Experiment flow

```mermaid
flowchart LR
    A["Labelled wafers"] --> B{"Split by lot"}
    B -->|75% of lots| C["Training lots"]
    B -->|25% of lots| H["Held-out lots"]
    C --> D["Lot-grouped cross-validation<br/>of four candidate models"]
    D --> E["Best macro-F1"]
    E --> F["Refit on all training lots"]
    F --> G["Score once"]
    H --> G
    G --> I["Class-wise metrics and<br/>lot-bootstrap interval"]
```

The held-out lots play no part in choosing the model.

## Modules

| Module | Responsibility |
|---|---|
| `wafer.py` | Map encoding, validation, unit-disc coordinates |
| `provenance.py` | The five evidence labels shown throughout the app |
| `data/wm811k.py` | Reads the legacy pickle without running code from it |
| `data/synthetic_wafers.py` | Wafer maps for the nine label categories |
| `data/synthetic_fab.py` | Lots, tools, measurements and planted problems |
| `ml/features.py` | Ring, edge-sector, Radon-style and cluster features |
| `ml/train.py` | Candidate models, lot split, evaluation, similarity search |
| `analytics/yields.py` | Yield models, windowed yield, loss Pareto |
| `analytics/spc.py` | Control charts, run rules, capability |
| `analytics/variation.py` | Variance components, tool commonality, confounding |
| `pipeline.py` | Runs experiments and builds the data the app shows |
| `app/` | Figures, pages and callbacks |

## Design decisions

**Features and tree models instead of a deep network.** Each feature has a physical meaning, the
experiment runs on a laptop CPU, and errors can be traced to a cause. The cost is probably some
accuracy on faint, irregular patterns.

**A restricted unpickler.** A pickle can run code when it is opened, and `LSWMD.pkl` is a download.
The loader resolves a short allow-list of names and swaps old pandas classes for inert stand-ins.
This also removes the dependency on a decade-old pandas version.

**The lot is the statistical unit.** Wafers in a lot share tools and history. Splits, bootstrap
intervals and tool comparisons all work on lots, because treating wafers as independent would
overstate the evidence.

**No dataset or model in the repository.** Only aggregate metrics are committed.
