# Benchmark inputs and partitions

Run these commands from the repository root. Data preparation was checked with Python 3.12, NumPy 2.3.5 and SciPy 1.17.0.

~~~sh
python3 -m pip install numpy==2.3.5 scipy==1.17.0
python3 benchmarks/fetch_data.py --cache raw --out data
python3 benchmarks/make_splits.py --data data
~~~

For a subset, append the same lowercase names to both commands. For example, append `colon wine` to each line. After populating the cache, pass `--offline` to the downloader to disable network requests. The scripts check existing files and refuse to overwrite conflicting values. Use a fresh output directory if the data or split protocol changes. Keep raw and processed files out of version control.

## Source and target choices

[Section 7.2.1 and Table 2](https://doi.org/10.1016/j.neucom.2025.129898) give the source families and dimensions. The [authors' public code](https://github.com/Selina-FEI/Neurocomputing_MSN/tree/85218a5bbd37b679d4dd372aab89024f1f0ba714/MSN_code) expects prepared partitions. It does not supply the original row IDs or identify the scalar targets for Parkinsons and Sarcos. Those two choices below are reconstruction assumptions.

| File stem | Full shape | Source and target |
| --- | --- | --- |
| colon | 62 × 2,000 | [scikit-feature](https://jundongl.github.io/scikit-feature/files/datasets/colon.mat), positive label +1, 22 positives |
| relathe | 1,427 × 4,322 | [scikit-feature](https://jundongl.github.io/scikit-feature/files/datasets/RELATHE.mat), positive label 2, 648 positives |
| pcmac | 1,943 × 3,289 | [scikit-feature](https://jundongl.github.io/scikit-feature/files/datasets/PCMAC.mat), positive label 2, 961 positives |
| basehock | 1,993 × 4,862 | [scikit-feature](https://jundongl.github.io/scikit-feature/files/datasets/BASEHOCK.mat), positive label 2, 999 positives |
| parkinsons | 5,875 × 16 | [UCI Parkinsons Telemonitoring](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring), motor UPDRS |
| sarcos | 48,933 × 21 | GPML [train](https://gaussianprocess.org/gpml/data/sarcos_inv.mat) and [test](https://gaussianprocess.org/gpml/data/sarcos_inv_test.mat) concatenated in that order, first joint torque |
| wine | 1,599 × 11 | [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality), red wine only, quality score |

The [downloader](fetch_data.py) pins SHA-256 digests for the six MAT files and two CSV members of the UCI archives. Each prepared file contains double-precision `X` with examples in rows, and a column vector `y` of 0/1 classes or raw regression values. The three document matrices use sparse storage. Preparation keeps the source row order and duplicate rows. No scaling or feature selection is fitted here.

Parkinsons uses only the 16 voice measurements in columns 7–22. Subject ID, age, sex, test time and both clinical scores are excluded from predictors. The separate `subject_id` and `y_total` vectors are for subject-level splits and secondary analyses. Sarcos uses columns 1–21 as inputs and column 22 as the target. All seven torque columns are excluded from predictors. Pooling matches the paper's row count and replaces the standard GPML partition.

## Evaluation plans

[make_splits.py](make_splits.py) writes `split_<name>.mat` with one-based numeric matrices `train`, `valid` and `test`. Each column is one independent random partition in seed order 1, 23, 347, 811, 1559. The generator is NumPy `default_rng([seed, index])`, with the dataset index starting at 1 in the order shown above. Each Parkinsons and Sarcos partition starts with a new sample of 2,000 distinct row IDs. The other datasets retain all rows.

Training and validation counts are the integer parts of 60% and 20% of the rows. Remaining rows go to the test set. Colon uses 49 training and 13 test rows with an empty validation matrix. Classification preserves class proportions using largest-remainder allocation. Regression shuffles the selected row IDs without using their targets. Each plan is a repeated holdout, so tests can overlap across repetitions.

| Dataset | Train / validation / test | Test rows with an identical training feature vector, by seed |
| --- | --- | --- |
| Colon | 49 / 0 / 13 | 0, 0, 0, 0, 0 |
| Relathe | 856 / 285 / 286 | 1, 1, 0, 0, 0 |
| PCMAC | 1,165 / 388 / 390 | 0, 0, 0, 0, 0 |
| Basehock | 1,195 / 398 / 400 | 0, 0, 1, 1, 1 |
| Parkinsons | 1,200 / 400 / 400 | 0, 0, 0, 0, 0 |
| Sarcos | 1,200 / 400 / 400 | 2, 0, 0, 0, 4 |
| Wine | 959 / 319 / 321 | 51, 56, 54, 64, 65 |

The counts above compare each test set against its training set alone. Repeated measurements for a subject can have different feature vectors. In every ordinary Parkinsons split all 400 test measurements come from subjects also represented in training. All 4,449 GPML test input vectors appear among the 44,484 GPML training vectors. Wine has 1,359 distinct feature vectors.

## Grouped sensitivity checks

Separate `grouped_<name>.mat` files use the same selected row IDs, matrix shapes and class counts. Parkinsons groups by subject ID. Relathe, Basehock, Sarcos and Wine group by exact feature vectors. Colon and PCMAC have no repeated input rows. Randomized subset sums assign whole groups to test, validation and training sets using `default_rng([seed, index, 1])`. No group crosses partitions. These files support additional sensitivity checks. They should be reported separately from the ordinary splits.
