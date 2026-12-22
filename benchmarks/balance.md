# Graph errors, sparsity and validation predictions

These opt-in checks extend the [graph experiment](graph.md). The default fit keeps its existing objective and graph proposal. All three new fitting options below target small, single-partition MSN11 regression problems. Only the prediction calibration requires a separate validation set.

~~~matlab
% E contains observed training links only. Split before preprocessing.
o = struct('k',1,'p',1,'edges',E,'coarseIter',160, ...
    'coarseGraph','diffusion','accelerate',true, ...
    'lambdaGrid',[.001 .002 .004]);
m = msn_fit(X,y,o);
disp(m.info.path)
disp(m.info.coarse)
[c,validation] = msn_calibrate(m,V,v);
raw = msn_predict(m,T);
calibrated = msn_predict(c,T);
~~~

## Which changes affect training?

- With a positive coarse budget, the default proposal joins vertices connected by triangles. A few false links can join distinct groups. Setting `coarseGraph='diffusion'` uses Markov clustering on unique undirected training links with unit self-loops. Square the column-normalized transition matrix, square entries and normalize again for up to 30 rounds. Stop at maximum absolute change ≤ 1e-9. Each vertex links to the first maximum in its column. Connected components of those links define the proposed blocks. No group count is supplied. The dense walk has cubic time per round and quadratic storage. This option is for small graphs.
- With `accelerate=true`, a contraction with no remaining cross-block links and at most 128 unknowns uses rescaled proximal steps. From iteration four the solver can also solve the current penalized quadratic on active signs, stopping at a sign crossing. It keeps the proximal step if the matrix is numerically singular or the step is unsafe. Check `faceSearch`, `faceSteps` and `rankSkips` in `info.coarse`. This can change the local solution. Fewer iterations need not imply lower wall time.
- Each block proposal must strictly improve the unrestricted fit at the **same penalties**, evaluated on the full smoothed objective with every original edge and multiplicity. This check does not establish global optimality or compare solutions at different penalties.
- A nonempty `lambdaGrid` sets both penalties to each listed value in turn. Every candidate starts from the same initialization. The training score is n log(RSS/n) + 2 q n/(n − q − 1), with an RSS floor for numerical stability. Count exact distinct nonzero coefficients separately within each row including any bias, then add one for noise variance to obtain q. This is a dimension proxy for AICc. Dependence, search and shrinkage limit its interpretation. Candidates with n ≤ q + 1 get infinite score. If all fail, use a fixed fit or try stronger penalties. The first minimum wins. The selected coefficients are returned unchanged. The full search costs multiple solves and is separate from the [optional subset refit](graph.md).

## Prediction

The default is still the equal-weight geometric median in Section 4.3. For regression queries with repeated fitted columns, the predictor can combine **exactly** matching vectors, preserve their neighbor counts and solve once per unique histogram in each batch. This shortcut applies to at most 16 distinct sites, at least eight queries, K ≥ 3 and up to 2^21 coefficient entries. For K equal to the training size all queries share one median. Floating-point operation order can change.

The optional `msn_calibrate` keeps training coefficients fixed. It selects a convex combination of the local prediction and the prediction from the mean training coefficient, weighted by sample frequency. Both retain the same global correction. It minimizes validation MSE subject to validation MAE no higher than for local prediction. Weight 1 gives the local predictor. Calling it again starts from the original endpoints. A refit clears an old weight. Use a validation set separate from training and testing. Neither metric is guaranteed to improve on new data.

## Paired benchmark

~~~matlab
addpath('benchmarks')
for design = {'masked','noisy','separated'}
    msn_balance(41001:41030,design{1},['balance-' design{1} '.csv']);
end
~~~

The three designs reuse 30 seeds. The [generator](private/msn_draw.m) follows our reconstruction of Section 7.1. It uses 45 training rows, 15 features, 60 validation and 60 test rows. The masked graph retains 189 of 315 within-group links. In the noisy control we **add** 40 false cross-group links. Both graph scores exclude every observed link, including false ones. In the separated control, two zero-coefficient covariates receive group-specific mean shifts of radius 3.5 in three equally spaced directions. Only this control supplies a group cue in the new inputs. These are simulated diagnostics. The missing original draws and qualitative Figure 3 preclude a numerical replication claim.

All runs start at zero, with no bias or scaling, mu = 0.5, 30 unrestricted and up to 160 coarse steps per penalty. Compare successive rows in each seed.

| Variant | Setting |
| --- | --- |
| triangles | Previous block proposal at both penalties 0.001 |
| diffusion | Change only the graph proposal |
| accelerated | Add the active-sign search when eligible. Omitted on noisy graphs |
| path | Also compare 0.001, 0.002 and 0.004 on training data |
| v4_refit | Separate masked control at 0.0001 with triangles and a subset refit. The two penalized objectives are undefined |

The [score implementation](private/msn_graph_scores.m) separates thresholded and exact support. Local zero hits require a truly active feature that remains active in the estimate. Deleted signals are truly nonzero entries estimated as exactly zero. Exact sharing requires distinct model vectors with an identical nonzero coefficient in different groups. Validation and test outcomes never enter the path criterion.

Across these 30 Octave 9.4 draws, the noisy link F1 rose from 0.284 to 1.000 at fixed penalties, although raw test RMSE rose from 1.850 to 1.896. On masked graphs the path raised exact entry F1 from 0.678 to 0.740, below the separate refit's 0.927. It also deleted more true entries (11.1% versus 8.2%). Local and calibrated RMSE were 1.928 and 1.594, while the plain mean reached 1.566. With separated inputs the respective values were 0.271, 0.272 and 1.568. Improved structure alone does not guarantee better predictions.

The compact real-data profile also writes `MSN_MIX` lines with seed, local weight, and test RMSE/MAE pairs for local, mean and blend, in that order. The validation set is reused for selection and calibration. The original `MSN_ROW` scores and timings exclude this extra experiment. The splits have been used during development. Treat the results as exploratory.
