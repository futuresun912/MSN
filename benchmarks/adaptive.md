# Adaptive sharing and regression prediction

Use these options separately to measure what changed. Neither option runs by default. The first changes the fitted coefficients. The second stores a prediction rule in a copy of a regression model.

~~~matlab
% X, y, E contain training rows, training responses and training links.
o = struct('k',1,'p',1,'mu',.5,'edges',E,'coarseIter',160, ...
    'coarseGraph','diffusion','coarseSearch','adaptive', ...
    'lambda1',1e-4,'lambda2',1e-3,'start','zero','maxIter',30, ...
    'standardize',false,'intercept',false);
m = msn_fit(X,y,o);
% V, v form a separate validation set. T contains new input rows.
[c,q] = msn_calibrate(m,V,v,'adaptive');
baseline = msn_predict(m,T);
prediction = msn_predict(c,T);
disp(q.predictor)
disp(q.localWeight)
~~~

## What can be shared during training?

The [support search](sparsity.md) tests same-feature equalities on small MSN11 graphs. With `coarseSearch='adaptive'`, the selected independent support determines the tolerance once, before any merge. Consider same-sign coefficients larger than twice their estimated noise scales. For two eligible terms a and b on the same feature, divide their absolute difference by the estimated residual standard deviation times the norm of the difference between rows a and b of the inverse QR factor R. The implementation floors this denominator at machine precision.

Let z be the median of those ratios. With at least two contrasts, multiply `shareTol` by max(0.5, 2 / (1 + (z / 2)²)) and cap at 1. Otherwise retain the original tolerance. The default base of 0.1 yields a range from 0.05 to 0.2. Inspect `m.info.coarse.pursuit.shareTol` and `contrasts` when a pursuit was attempted. All merges must still improve the training AICc. The proposal must lower the full penalized objective compared with the unrestricted iteration at the same penalties.

This pooled heuristic assumes that the contrasts convey information about one another. It can merge unequal coefficients when only a few contrasts differ. Sampling noise, prior selection and shrinkage all affect its scale. It does not establish statistical equality. When graph components are disconnected, the additional equality search is responsible for exact sharing across them.

## What changes at prediction time?

Three-argument `msn_calibrate` retains the [original MAE constraint](balance.md). The fourth argument `'adaptive'` uses a single validation score, RMSE + MAE, as in the regression grid search. Both metrics use target units. Each candidate interpolates between the training coefficient mean and one local estimate. Any global residual is added once. The candidates include the paper's equal-weight Weber estimate and one of two alternatives.

- For an accepted small graph contraction with 2–16 distinct coefficient vectors, at least three observations per site and informative training contrasts, try soft assignment to those sites. A site consists of rows with identical coefficients and bias. Estimate training frequencies and diagonal within-site variances. After centering, shrink each site's mean in feature j by max(0, 1 − (1 + log d) / Fⱼ), where d is the retained input width and Fⱼ is the ratio of between-site to within-site mean squares. Use the resulting means in a shared diagonal Gaussian model with the training frequencies as priors. The normalized probabilities weight the fitted coefficient vectors. Inspect `q.gate.columns` when `q.predictor` is `'sites'`. These are transformed input coordinates. As with nearest neighbors, a feature with a zero regression coefficient can still affect routing.
- Otherwise try convex averages of the K nearest coefficient vectors, with weights proportional to the inverse squared distance raised to power 1, 2 or 4. A query with exact matches splits weight equally among matches within K. Distances near numerical cancellation are checked directly. Read `q.distancePower` for the selected exponent. Zero denotes another rule.

A bisection on a subgradient of the convex validation loss compares the interior optimum with both endpoints. If the mean is no worse than raw Weber and the best candidate's gain over the mean is within one estimated standard error, use the mean. For error vectors u at the mean and r at the candidate, each paired contribution is

~~~text
abs(u_i) − abs(r_i) + (u_i² − r_i²) / (RMSE(u) + RMSE(r)).
~~~

The quadratic term is zero when both errors vanish. The sample standard deviation of these contributions divided by the square root of the validation count gives `q.gainSE`. The pre-fallback improvement is `q.candidateGain`. This is a selection heuristic, especially when validation observations are dependent or also used to select a fit. It offers no test guarantee. Either individual validation metric can worsen. No validation rows or responses are stored. Recalibrating replaces the prior rule.

## Reproduce the comparisons

~~~matlab
addpath('tests','benchmarks')
test_msn
for design={'masked','noisy','weak','moderate','strong','subtle','near','mixed','opposite'}
    msn_adaptive_study(56001:56050,design{1},['adaptive-' design{1} '.csv']);
end
~~~

Each [simulation](msn_adaptive_study.m) uses the same Section 7.1 reconstruction as [the fixed-tolerance controls](sparsity.md), including 40% masked training links. Noisy adds 40 incorrect links. Weak, moderate and strong add group offsets of radius 0.75, 1.5 and 3.5 to two inputs with zero regression coefficients. Subtle and near multiply the middle group's overlapping effects by 1.1 and 1.25. Mixed changes two of four by 25%. Opposite reverses all four signs. Each design reuses the random draws across the two training variants, four prediction methods and related controls. The independent unit within a design is the seed.

Compute exact sharing F1 as 2 × true_ties / (target_ties + all_ties) where target_ties is positive. Report false_ties / (eligible − target_ties) when the denominator is positive. This rate concerns unequal effects with two true nonzero values. The all_ties count also includes fitted ties at true zeros. Each draw has 270 local zero positions and 225 true signals. These quantitative comparisons extend the paper's qualitative figure.

For [real data](datasets.md), first prepare the original files. Generate a second panel with `python benchmarks/prepare_calibration.py data data-fresh`. Then run from the checkout root with the benchmark folder on the MATLAB path.

~~~matlab
msn_calibration_study('data','calibration-original.csv');
msn_calibration_study('data-fresh','calibration-fresh.csv');
~~~

The [real-data benchmark](msn_calibration_study.m) uses one compact fit per split and compares raw Weber, the mean, classic calibration and adaptive calibration. Validation rows are reused after model selection. Neither step uses test targets. Ordinary splits can share patients or feature vectors. Grouped splits keep patients together for Parkinsons and identical feature vectors together for Wine and Sarcos. Five additional seeds 55001–55005 change the splits of the same source data. Repeated holdouts can overlap. Timings separate model selection, calibration and the median of four warmed prediction calls, alternating order. The two prediction extensions should be compared separately from the original MSN results.
