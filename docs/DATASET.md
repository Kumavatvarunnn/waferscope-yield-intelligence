# Dataset: WM-811K

WM-811K (`LSWMD.pkl`) holds wafer maps collected in real production. It was released with
[Wu, Jang and Chen, 2015](https://doi.org/10.1109/TSM.2014.2364237).

**The dataset is not in this repository.** You download your own copy.

## Get it

1. Download it from [Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) and check the
   terms shown there. The original MIR Lab page is <http://mirlab.org/dataSet/public/>.
2. Unzip it. `LSWMD.pkl` is about 2.1 GB. Loading it needs about 3 GB of free memory.
3. Convert it and run the experiment:

```bash
waferscope prepare-wm811k path/to/LSWMD.pkl
waferscope experiment-wm811k
```

Converted files go to `data/`, which Git ignores. Restart the app and choose **WM-811K** as the
data source.

## Licence

The Kaggle copy is marked "CC0: Public Domain". That mark was set by the person who uploaded it,
and no statement from the original authors was found. To be careful, this project redistributes no
wafer maps and no trained model, only aggregate counts and scores. The MIT licence of this
repository covers the code and does not cover the dataset.

## What the file contains

Counted from the file by `prepare-wm811k`
([`reports/wm811k_summary.json`](../reports/wm811k_summary.json)):

| Quantity | Count |
|---|---:|
| Wafer maps | 811,457 |
| Lots | 46,293 |
| Labelled wafers | 172,950 |
| Labelled wafers with a pattern | 25,519 |
| Different die-grid shapes | 632 |

The Kaggle page states 46,393 lots, 100 more than there are distinct lot names in the file. The
reason is unknown. This project uses the counted value.

| Label | Wafers | | Label | Wafers |
|---|---:|---|---|---:|
| none | 147,431 | | Scratch | 1,193 |
| Edge-Ring | 9,680 | | Random | 866 |
| Edge-Loc | 5,189 | | Donut | 555 |
| Center | 4,294 | | Near-full | 149 |
| Loc | 3,593 | | | |

## Columns

| Column | Meaning |
|---|---|
| `waferMap` | 2-D array: 0 = no die, 1 = passed, 2 = failed |
| `dieSize` | Number of dies on the wafer |
| `lotName`, `waferIndex` | Lot and position in the lot |
| `trianTestLabel` | Published Training/Test flag (the misspelling is in the file) |
| `failureType` | Expert label, empty for most wafers |

## Known limits

- No tool, time, product or measurement data, so SPC and tool analysis are impossible on it.
- Labels describe the shape seen by an expert, not a confirmed cause.
- One label per wafer, even if two patterns are present.
- How the labelled wafers were chosen is not documented, so class shares and yields computed from
  them may not represent the fab.
