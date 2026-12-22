# Multi-level sparse network lasso

[![MATLAB and Octave](https://github.com/futuresun912/MSN/actions/workflows/matlab.yml/badge.svg)](https://github.com/futuresun912/MSN/actions/workflows/matlab.yml)

MATLAB implementation of [Fei et al., Neurocomputing 635 (2025), 129898](https://doi.org/10.1016/j.neucom.2025.129898). MSN learns a linear model for each training example. A graph penalty encourages neighbors to share coefficients, while a second penalty can drop a feature across all examples. For a new input, inference computes the geometric median of nearby coefficient vectors.

This reimplementation uses a different solver from the [original release](https://github.com/Selina-FEI/Neurocomputing_MSN/tree/85218a5bbd37b679d4dd372aab89024f1f0ba714). The core needs no extra toolboxes, Python or downloaded data. Run from the repository root with a recent MATLAB or GNU Octave.

## Quick start

~~~matlab
x = linspace(-3,3,90)';
X = [x, cos(x), sin(4*x)];
y = 2*x + cos(x);
m = msn_fit(X(1:70,:),y(1:70));
[pred,score] = msn_predict(m,X(71:end,:));
rmse_mae = msn_metrics(y(71:end),score,'regression')

o = struct('task','classification','neighbors',5,'lambda1',1e-4,'lambda2',1e-4);
c = msn_fit(X, x>0, o);
[label,margin] = msn_predict(c,[0 1 0]);
addpath('tests')
test_msn
~~~

Supply observations in rows and a numeric target vector. Binary labels may be any two distinct finite numbers. The larger label is positive, including at a zero margin. Use the second prediction output for AUC. Ties receive their average rank. For an independent classification evaluation, supply both classes with the same coding used at fit time.

- `model.Theta` is features × training rows in **transformed coordinates**. Excluded rows are zero. The bias is separate. Pass the original input features to `msn_predict`. Its optional third output contains the local vector in selected-column order, with the intercept last if present.
- `model.info` includes the objective history, iteration count, stop flag, row norms and unique-edge norms. With a single partition, `[model,initial]=msn_fit(X,y,o)` also returns the pre-update model.
- The [option definitions](private/msn_options.m) list defaults. Use `edges` as a one-based two-column array to supply training links. The default `[]` builds a 10-neighbor graph. Use `zeros(0,2)` to disable edges. Repeated and reciprocal links count with multiplicity. Self-links are excluded by index. Equal distances break by index.
- `partitions>1` enables training-only k-means, sequential local fits and a global ridge residual correction following Algorithm 1. Use an automatic graph. See `model.info.parts` for per-part diagnostics.
- `MSN_Lasso(data,target,hp)` and `MSN_Lasso_boost(data,target,hp)` accept the common preprocessed train/validation fields from the original scripts. A final column of ones indicates a bias. Use `hp.num_cluster` for partitioning. Old inner-loop and initialization options do not map one-to-one. Disabling warmup starts at zero. The wrappers use the new optimizer and equal-weight prediction. EV uses the residual variance ratio.

## Choosing a solver

The default `classic` benchmark keeps the previous objective, candidate grid and iteration caps. It remains available for comparisons with [commit 40c7177](https://github.com/futuresun912/MSN/tree/40c7177d26024e31b8f254b082d40fa374d2a9d5). Large edge arrays now use blocks of whole edges, and nearest-neighbor search uses partial selection where possible. Weber inference stops processing finished queries in batches.

For MSN22, a positive `anchor` adds a quadratic penalty on distance from the training-only initialization. Use this extension when a stable local fit near a useful initializer is desirable. The convex objective and its error bound apply to the selected training features and fixed graph. They say nothing about the optimality of the feature selection, validation search or test predictions.

~~~matlab
o = struct('anchor',0.1,'gapTol',1e-4,'maxIter',200);
[m,warm] = msn_fit(X,y,o);
disp([m.info.converged, m.info.relativeGapBound])
~~~

- With `anchor=0`, the original stopping rule is unchanged and gap fields are NaN. A positive value requires `k=p=2`. Check `model.info.objectiveStable` separately from `model.info.converged`, which also requires the gap test when anchoring is enabled.
- Use `o.support=[1 3 5]` to restrict a fit to those input features. The initializer, preprocessing and graph are rebuilt in that subspace. Pass the original width to `msn_predict`. Excluded coordinates cannot affect the result. Set `o.sparseTheta=true` to store the coefficient matrix in sparse format when screening removes most columns.
- See [the optimization bound and validation protocol](benchmarks/anchored.md). The two profiles use separate output directories. Each run reports both metrics from a single selected model.

## Optimization

For MSN22 the training criterion is mean logistic loss or half mean squared error plus

$$
2\sqrt{\lambda_1\lambda_2}\left[\mu\sum_{(i,j)\in E}\|w_i-w_j\|_2+
(1-\mu)\sum_{f=1}^{d}\|W_{f,:}\|_2\right].
$$

The optional bias participates in fusion only. This follows by minimizing Eq. (19) over each positive scale, using a limiting value at zero. For a group norm $t=\|\theta_g\|_p$, let $a=(p\lambda_2/(k\lambda_1))^{1/(k+p)}$. Its cost before mixing is $(\lambda_1 a^k+\lambda_2/a^p)t^r$ with $r=kp/(k+p)$. For mixed exponents this uses the derivative of Eq. (19), which includes the factor $p/k$ in the scale equation. It differs from the convention in Eq. (26).

A primal-dual iteration uses a sparse incidence matrix, a feature-row proximal step and edge-wise dual projections. For MSN11, MSN12 and MSN21, the nonconvex power is replaced by $(t+\epsilon)^r-\epsilon^r$ and linearized every ten steps. These variants are approximate. Objective values can fluctuate. The stop flag checks two successive small relative objective changes after the minimum iteration count. It gives no optimality certificate. A false flag means the iteration limit was reached.

Training keeps dense coefficient and dual arrays of order $d(n+|E|)$ in the retained dimension. Exact neighbor search uses distance blocks and still takes quadratic work in the sample count. Prediction solves the equal-weight Weber problem in Section 4.3 with a corrected update at coincident sites. The earlier code uses distance weights. Standardization, screening, local fits and graph construction use training rows only.

## Benchmark

Follow [dataset preparation](benchmarks/datasets.md) to fetch and verify the seven public inputs. No data files are distributed here.

~~~matlab
addpath('benchmarks')
run_msn('data','logs','split')
run_msn('data','logs','grouped')
msn_synthetic([1 23 347 811 1559],'synthetic_ridge.csv','ridge');
msn_synthetic([1 23 347 811 1559],'synthetic_components.csv','components');
~~~

~~~sh
python3 benchmarks/summarize.py --logs logs --out results
~~~

Use a fresh log directory for each runtime. Pass `--plan split` when running only the primary panel. The [printed reference values](benchmarks/paper_targets.csv) are read only at reporting time. Positive gain means improvement for either direction. See the [synthetic protocol and results](benchmarks/synthetic.md) for the masked-graph study.

### Classic profile compared with Table 4

The following are five-split **reconstruction** means in Octave 9.4. Standard deviations are across splits. The published row indices and two scalar target choices could not be verified. We used motor UPDRS and the first joint torque. These comparisons describe numerical differences under the stated protocol. They do not establish significance or exact replication.

| Dataset | Metrics | Paper | Reconstruction, mean ± SD |
| --- | --- | --- | --- |
| Colon | ACC / AUC ↑ | 0.6923 / 0.7704 | 0.7538 ± 0.1141 / 0.8000 ± 0.1403 |
| Relathe | ACC / AUC ↑ | 0.8511 / 0.9172 | 0.8860 ± 0.0273 / 0.9471 ± 0.0098 |
| PCMAC | ACC / AUC ↑ | 0.8069 / 0.8962 | 0.9010 ± 0.0192 / 0.9650 ± 0.0087 |
| Basehock | ACC / AUC ↑ | 0.9291 / 0.9805 | 0.9680 ± 0.0072 / 0.9934 ± 0.0042 |
| Parkinsons | RMSE / MAE ↓ | 7.3904 / 5.8062 | 7.0339 ± 0.3075 / 5.6268 ± 0.2897 |
| Sarcos | RMSE / MAE ↓ | 4.4922 / 3.1143 | 4.2212 ± 0.3596 / 2.8471 ± 0.1627 |
| Wine | RMSE / MAE ↓ | 0.6777 / 0.5090 | 0.6667 ± 0.0271 / 0.5058 ± 0.0248 |

The [fixed grid](benchmarks/msn_grid.m) differs from the paper's exhaustive search. We developed the presets using training and validation data. Colon has a fixed 128-feature preset and no validation split. Text uses a training-only term contrast, TF-IDF and 384 or 512 terms. Regression compares ridge, local ridge and optional Gaussian kernel ridge tangents with linear or asinh inputs. The kernel is discarded after initialization. One candidate per split is selected by mean validation ACC/AUC or mean validation RMSE/MAE. The same candidate supplies both test scores.

All 35 selected fits reduced their initial objective. Only 2 reached the relative tolerance within the prescribed 24–500 iterations. These are early-stopped models. Compared with their own starting predictions, eight metric means improved, one tied and five worsened. Initialization and preprocessing contribute to the results. Exact active row fractions were 6.40%, 11.66%, 13.01% and 8.57% on the four classification tasks, including the effect of screening. All three regression tasks retained every feature. Near-zero diagnostics use 10% of the corresponding mean and do not change predictions.

Repeated rows and subjects matter. Five grouped checks on each of five datasets met eight of ten printed reference means. Holding out whole Parkinsons subjects raised RMSE / MAE to 8.4985 / 7.1198. The ordinary split includes measurements from every test patient in training.

## Citation

~~~bibtex
@article{fei2025multilevel,
  title = {Multi-level sparse network lasso: Locally sparse learning with flexible sample clusters},
  author = {Fei, Luhuan and Wang, Xinyi and Wang, Jiankun and Sun, Lu and Zhang, Yuyao},
  journal = {Neurocomputing},
  volume = {635},
  pages = {129898},
  year = {2025},
  doi = {10.1016/j.neucom.2025.129898}
}
~~~
