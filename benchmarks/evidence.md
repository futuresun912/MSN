# What the MSN experiments test

Use a clean checkout and [prepare the seven datasets](datasets.md) before the real-data runs. The experiments below address separate questions. Results in this note use single-threaded GNU Octave 9.4. Random streams can differ between MATLAB and Octave. The paper's original splits and Fig. 3 draws are unavailable.

## Four kinds of structure

~~~matlab
addpath('benchmarks')
msn_mechanism(21001:21020,'mechanism.csv');
msn_recovery(10001:10020,'recovery.csv');
~~~

The [masked-graph experiment](synthetic.md) reconstructs Section 7.1. Its observed graph already separates the groups. The additional controlled experiment below starts all coefficients at zero. Its 16 rows have an orthogonal four-column design repeated in two blocks. Each block is a clique and one edge connects them. One coefficient is shared, one changes sign, one is active in only one block and one is entirely irrelevant. Magnitudes are uniform on [1.5,2.5]. Noise has standard deviation 0.1. The solver receives a graph, covariates and targets. It has no screening or support constraints.

All runs use equal penalties of 0.001, a smoothing offset of 0.0001 and 500 iterations. We set the mixing weight to 0.5 except for the single-penalty controls. These settings were developed on a noiseless fixture. Support F1 uses exact nonzeros. Fusion uses a coefficient-vector distance at most 0.05. A shared pair requires two magnitudes above 0.05 and a difference at most 0.05. Training pairs, including observed edges, are used here. The separate masked study measures hidden links.

| Variant | Row F1 | Entry F1 | Sample pair F1 | Shared nonzero F1 | Relative coefficient error |
| --- | ---: | ---: | ---: | ---: | ---: |
| MSN11 | 1.0000 | 0.9136 | 1.0000 | 0.7500 | 0.0157 |
| Row penalty only | 0.8571 | 0.7692 | 0.1572 | 0.0000 | 0.8662 |
| Edge penalty only | 0.8571 | 0.7692 | 1.0000 | 0.7500 | 0.0193 |
| MSN11 with shuffled graph vertices | 0.8643 | 0.7755 | 0.2109 | 0.2365 | 0.7681 |
| MSN22 | 0.8571 | 0.7692 | 0.9248 | 0.6278 | 0.0223 |

MSN11 dropped the irrelevant feature in all 20 draws. It produced only 0.4 exact zeros on average within the remaining rows, where the truth has eight. Thus high overall entry F1 can coexist with weak sample-specific exclusion. The edge term alone matched both pair scores. This is a capability check on a small design with an informative graph. It cannot establish superior generalization.

## Controlled comparisons on real datasets

~~~matlab
addpath('benchmarks')
for d={'colon','relathe','pcmac','basehock','parkinsons','sarcos','wine'}
    msn_controls('data',d{1},1:5,['controls-' d{1} '.csv']);
end
for d={'colon','wine','parkinsons','sarcos'}
    msn_path('data',d{1},['path-' d{1} '.csv']);
end
~~~

The 350 control records use the first candidate from each classic family, including its ridge start, preprocessing and cap. They cover seven datasets, five split columns and ten variants. The four power settings address Table 3. Setting the mixture to 0 or 1 isolates row or edge penalties. Setting `fixedAlpha` to `edges`, `rows` or `both` fixes the corresponding scales at one for unanchored MSN22. This changes each affected group cost in Eq. (19) to the squared Euclidean norm times its mixing weight and lambda2. The trace omits the constant lambda1 term. A repeated edge keeps its multiplicity. A fixed row uses quadratic shrinkage and a fixed edge uses the proximal map of the quadratic conjugate. Setting a regularization parameter to zero in the profiled formula would remove both penalties.

| Control | MSN22 higher quality | Tied | MSN22 lower quality |
| --- | ---: | ---: | ---: |
| Initial ridge | 11 | 0 | 3 |
| Row penalty only | 5 | 1 | 8 |
| Edge penalty only | 7 | 2 | 5 |
| Fixed edge scales | 3 | 2 | 9 |
| Fixed row scales | 8 | 1 | 5 |
| Both fixed | 8 | 3 | 3 |
| MSN11 | 7 | 1 | 6 |
| MSN12 | 7 | 0 | 7 |
| MSN21 | 7 | 0 | 7 |

Each count compares 14 five-split means with tolerance 1e-10, reversing the sign for errors. These are fixed-budget controls, without separate tuning for each variant. Only 10 of the 35 MSN22 fits reached the objective stability criterion. The control results do not show uniform dominance of the full model. They cannot replace the original tuned ablations in Figs. 5 and 6.

The path script follows the MSN22 grid of Fig. 4 on the first split of four datasets, including Parkinsons in place of Relathe for the full-width stress test. It covers 28 settings per dataset and separately records the Fig. 11 setting. All input features enter each fit. No threshold changes a prediction. Fused edges use exact equality, near edges use 10% of the mean edge norm and near entries use 10% of mean absolute magnitude over active rows. The graph includes unique training edges only. Inspect the stability flags and count of nonzero rows before interpreting high sparsity. The iteration count of this primal-dual solver is not the outer iteration count of the paper's alternating solver.

In Octave, exact partial row removal (some but not all features) occurred in 14 of 112 grid fits. Nine of those also met the stability rule. With both penalties set to 0.01 and the mixture set to 0.5, the stability rule took 469 steps on Colon, 62 on Parkinsons, 218 on Sarcos and 443 on Wine. This implementation cannot confirm convergence within ten iterations.

## Divide and conquer

~~~matlab
msn_divide('data','divide.csv')
~~~

Following Figs. 8 and 9, this evaluates basic and four-part MSN22 at 200 to 1,200 training rows in increments of 200, then 2, 4, 6, 8 and 10 parts at 1,200 rows. Ordinary splits on Parkinsons and Sarcos use the same 400 held-out rows per split. Both penalties equal 0.001, the mixing weight is 0.5 and K is 10. The local-only column removes the global residual correction from the same fit.

At 1,200 training rows, four partitions reduced mean RMSE from 7.4221 to 7.2606 on Parkinsons and 4.6377 to 4.3709 on Sarcos. In a separate serial timing check with three alternating-order pairs per split, the median of the five within-split median training speed ratios was 3.68 and 0.99 respectively. Speed gains depend on the dataset. Only 7 of the 12 dataset and size pairs improved mean RMSE. The implementation can use an existing MATLAB worker pool. These timings are serial and do not evaluate actual parallel workers.
