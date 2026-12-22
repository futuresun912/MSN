# Local slope budgets and feature sharing

These two optional experiments address different questions. Neither changes the default estimator. Use the first for a per-example slope limit in anchored MSN22 regression. Use the second to study equality between coefficients in small MSN11 regression graphs.

## Bound the number of nonzero slopes

~~~matlab
% X,y are training data. V,v are independent validation rows. T is for prediction.
o = struct('anchor',.1,'start','local','localBudget',3,'accelerate',true);
m = msn_fit(X,y,o);
c = msn_calibrate(m,V,v,'adaptive');
[pred,~,W] = msn_predict(c,T);
assert(all(sum(m.Theta~=0,1)<=3))
assert(all(sum(W(1:end-1,:)~=0,1)<=3))
disp([m.info.converged m.info.relativeGapBound])
~~~

Use a positive integer, an intercept, one partition and an initializer other than zero. The default is Inf. A cap at or above the retained width leaves the original fit unchanged. Inspect the actual training coefficients in `m.Theta` and the allowed positions in `m.info.localSupport` when a restriction is imposed. The latter and W use the order in `m.transform.columns`. The last row of W is the bias. With a nonlinear feature map, coefficients describe the transformed input.

1. For each training site i, rank transformed slopes f by the magnitude of their initial coefficient times the root sum of squared differences between coordinate f at i and its K nearest training neighbors. Divide by the common square root of K to interpret this as RMS change. For a single training row use coefficient magnitude alone. Neighbors use transformed training coordinates even if explicit fusion links are supplied.
2. Freeze the top positions before optimization. Transfer each removed term's value at i into that site's initial bias. This preserves the initial prediction at i. Each proximal step projects onto the allowed coordinates before applying row shrinkage. The anchor uses this restricted initialization.
3. For a query, first choose neighbors on the full retained input. Take the nearest training site's support and replace each omitted coordinate by its value at that site for the affine prediction. In W this is equivalent to a zero slope and an intercept adjustment. Validation, pooling, Weber and distance weighting use the same restriction. Even the pooled endpoint uses a site-specific projection when a budget is active.

The graph and interpolation weights can still depend on the other retained features. The bound counts active slopes in each returned affine model. It does not guarantee fewer feature measurements, sparse derivatives of the entire predictor or discovery of a causal subset. The cap is an extra constraint. The original paper does not specify this quota.

For a fixed graph, initialization and support, the feasible coordinates form a linear subspace. In the [anchored bound](anchored.md), set the residual to zero on fixed coordinates before optimizing the row dual and computing its squared norm. The restricted anchor and iterate already vanish there. Any normal component has zero pairing with feasible points. The resulting certificate covers this constrained convex problem only. It gives no bound for choosing the best support or generalizing to held-out data.

## Choose a cap on validation data

~~~matlab
addpath('benchmarks')
[m,sel,models] = msn_local_select(X,y,V,v);
disp([sel.budgets(:) sel.validation])
disp(sel.budgets(sel.selected))
[pred,~,W] = msn_predict(m,T);
~~~

Select the compact regression configuration and global support first. Compare its full retained width with 75% and 60% of that width, rounded to the nearest positive integer, removing duplicates. Refit both restricted candidates and calibrate all candidates on the same validation rows. Choose the smallest converged cap with **both** validation RMSE and MAE at most 1.01 times the corresponding unrestricted value. Otherwise keep the original candidate. This rule permits a dense result. For a strict limit, pass `localBudget` directly to `msn_fit`. The 1% guard is a validation rule and test losses can increase more.

## Compare individual features before merging

In the [small graph example](adaptive.md), set `o.coarseSearch='feature'` before fitting. The same limits as the shared pursuit apply, including at most five coarse blocks and 128 block coefficients. After the independent support search, consider strong same-sign terms on the same feature. For a pair a,b let u be their larger absolute coefficient. Estimate s from the residual standard deviation times the norm of the difference of rows a and b of the inverse triangular QR factor, floored at eps(u). With z equal to their absolute difference divided by s, and r equal to shareTol times u divided by s, compute

~~~text
L = log(1 + r^2) - z^2 r^2 / (1 + r^2)
~~~

L is twice the log likelihood ratio comparing zero-mean Gaussian contrasts with variances s² and s² + (shareTol × u)². This is a training heuristic after model selection. It has no calibrated significance level.

- Require a relative difference no larger than shareTol and L ≥ 0. If all z ≤ 2, double the relative limit and allow L ≥ −1.
- If at least half the contrasts have z > 2 and none have L ≥ 0.25, skip sharing.
- Freeze compatibility before merging. Every cross-pair must pass, so an intermediate term cannot link two incompatible terms. The training score and full penalized objective still govern acceptance.

Where pursuit runs, `m.info.coarse.pursuit.comparisons` contains feature index, two initial term indices, relative difference, z, L and eligibility. The last column only permits a proposal. Check the final coefficients for actual sharing.

## Reproduce the comparisons

Prepare inputs as in [datasets.md](datasets.md), then run the following command from the repository root.

~~~sh
python3 benchmarks/prepare_calibration.py data data-final --full-panel
~~~

~~~matlab
addpath('benchmarks')
msn_local_study('data','local-original.csv');
msn_local_study('data-final','local-fresh.csv');
run_msn('data-final','logs-final','split',{'colon','relathe','pcmac','basehock'},'compact')
for design={'masked','noisy','weak','moderate','strong','subtle','near','mixed','opposite'}
    msn_adaptive_study(66001:66050,design{1},['feature-' design{1} '.csv'],true);
end
~~~

The original panel uses seeds 1, 23, 347, 811 and 1559. The new panel uses 65001–65005 on the same data sources. Only ordinary splits are compared with Table 4. Grouped regression separates subjects for Parkinsons and identical input rows for Sarcos and Wine. The historical row assignments are unknown. Parkinsons uses motor UPDRS and Sarcos uses first torque.

In each local CSV, methods 1–3 are the full retained width and the two fixed caps. Method 4 repeats the validation choice. Methods 5–6 are unanchored MSN11 and MSN21 controls on the same global support and initializer family, with mu 0.1, both penalties 0.001 and up to 60 iterations. These are diagnostic settings without a convergence guarantee. The CSV records raw Weber and calibrated losses separately. Exact zeros exclude the bias and globally inactive rows. Divide local_zeros by train_entries and test_zeros by test_entries when the denominators are positive. Patterns counts distinct training supports. Search time is common to all rows of a split. For method 4, extra time includes calibration of the baseline and both extra fits with their calibrations. Report timings separately per runtime.

In each feature CSV, the variant identifies the training rule. Compare the same prediction columns across rules. Exact sharing excludes zero coefficients, identical whole models and observed training links. Compute per-draw F1 as twice true_ties divided by all_ties plus target_ties, omitting designs with no targets. Compute false_ties / (eligible − target_ties) only where that denominator is positive. See [the sparsity controls](sparsity.md) for the simulation assumptions.
