# Synthetic recovery check

From the repository root, run the following in MATLAB or GNU Octave. The CSV path is optional and must be new.

~~~matlab
addpath('benchmarks')
seeds = [1 23 347 811 1559];
[r,example,names] = msn_synthetic(seeds,'synthetic_ridge.csv');
c = msn_synthetic(seeds,'synthetic_components.csv','components');
disp(names(7:16))
for k = 1:2
    disp(mean(r(r(:,2)==k,7:16),1))
    disp(mean(c(c(:,2)==k,7:16),1))
end
[~,order] = sort(example.group);
imagesc([example.truth(:,order); example.Theta11(:,order); example.Theta22(:,order)])
colorbar
~~~

## Reconstructed protocol

Section 7.1 and Fig. 3 of [Fei et al. (2025)](https://doi.org/10.1016/j.neucom.2025.129898) describe three groups in 15 dimensions. The figure shows MSN11 and normalized RMSE and MAE bars for three methods. Neither the original draws nor a numerical denominator for those bars is specified. This script reports raw RMSE and MAE and evaluates MSN22 separately.

Each group supplies 15 training and 20 validation rows. We add another 20 test rows per group, used only after selecting the model. Each split has independently shuffled rows. Every feature is an independent standard normal draw. In the ground-truth matrix, group 1 uses features 3–7, group 2 uses 6–10 and group 3 uses 9–13. Each active feature receives one standard normal coefficient shared wherever it is active. We use Gaussian noise with variance 0.01. The same seed and inputs are used for both variants within each runtime. MATLAB and Octave may produce different draws.

We interpret the graph as 315 undirected within-group training links and randomly remove 126 without replacement. The solver sees the 189 remaining training links. Neither coefficients nor validation or test group IDs enter fitting or prediction. Each variant selects one model per seed from the 15 combinations of equal penalties 0.0001, 0.001, 0.01, 0.1 and 1 with mixing weights 0.2, 0.5 and 0.8, minimizing validation RMSE. Testing uses ten nearest neighbors in feature space.

## Comparing starting points

The default ridge start uses one training fit shared across all samples. The optional components start uses a ridge fit in each connected component of the observed training graph. It can infer group membership from retained links even when many links are absent. The same penalty and graph are then optimized. The component variant directly exploits graph connectivity at initialization, so strong clustering may partly reflect its initial state. Report both variants. Choosing a start from test errors or ground-truth support would bias the comparison.

## Reading the results

- `row_f1` and `entry_f1` compare active rows and entries with the exact support. A row is active if its norm exceeds 10% of the mean row norm. An entry is active if its magnitude exceeds 10% of the mean absolute coefficient.
- `cluster_f1` treats the 126 hidden links as positives and all 675 cross-group pairs as negatives. A pair is predicted fused if its Euclidean coefficient distance is at most 10% of the mean distance across these 801 pairs.
- `shared_f1` measures shared nonzero coefficients across different groups. A match requires two active estimates with an absolute difference at most the entry cutoff. The 900 true matches come from four shared coordinates and 225 cross-group sample pairs each.
- `relative_theta_error` divides the Frobenius error by the norm of the true matrix. `row_sparsity` and `entry_sparsity` are inactive fractions at the diagnostic cutoffs. `exact_zero_fraction` counts exact zeros among all 675 coefficients. No threshold modifies predictions.
- `selected_iterations` and `selected_converged` describe the model chosen by validation RMSE. `grid_converged` counts the fits that satisfied the stopping criterion within the iteration budget, out of `grid_size`. The flag `component_start` distinguishes the two initializations.
- `population_rmse_floor` helps interpret the feature-only test. Under independent standard normal features the latent group of a fresh row is independent of its features. Even if the three coefficient vectors were known, the minimum expected squared error for a single row predicted from its features alone equals 0.01 plus the mean squared distance of those vectors from their centroid. This column takes its square root. It is a population reference, so a finite test set may score below it.

Strong link recovery can coexist with large prediction errors here. After generating the targets, we use the true group IDs only to construct the masked training graph, compute the diagnostics and order the plot. The output does not establish numerical reproduction of the normalized bars in Fig. 3.


## Five-seed check in GNU Octave 9.4

Each row reports the mean of five models chosen using validation RMSE. The last column counts the selected fits that met the relative objective tolerance of 0.0001 by iteration 500. Scores include fits that reached the cap.

| Variant | Start | Validation RMSE | Validation MAE | Test RMSE | Test MAE | Row F1 | Entry F1 | Link F1 | Shared F1 | Reached tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MSN11 | ridge | 1.8581 | 1.3709 | 2.1170 | 1.5534 | 0.8127 | 0.5689 | 0.4850 | 0.0466 | 2/5 |
| MSN11 | components | 1.9308 | 1.3785 | 2.2574 | 1.6294 | 0.6097 | 0.5003 | 0.8487 | 0.0000 | 4/5 |
| MSN22 | ridge | 1.8089 | 1.3432 | 1.9610 | 1.4843 | 0.8462 | 0.5053 | 0.1002 | 0.1426 | 1/5 |
| MSN22 | components | 1.9079 | 1.3610 | 2.1860 | 1.6092 | 0.7968 | 0.5405 | 0.9397 | 0.1194 | 3/5 |

The graph-based start increased hidden-link F1 for both models. Test errors rose and cross-group recovery of shared nonzero coefficients remained weak. The observed graph contains no cross-group edges, so the fusion term never directly compares those coefficients. The mean population RMSE reference was 1.6582. Across the full grid, 210 of 300 fits reached the stopping tolerance.

## Separating initialization from MSN11 recovery

Run the following **additional** experiment using the same simulator and recovery metrics as above.

~~~matlab
addpath('benchmarks')
[r,example,names]=msn_recovery([1 23 347 811 1559],'recovery.csv');
repeat=msn_recovery(10001:10020,'recovery_repeat.csv');
for j=1:4
    disp(mean(repeat(j:4:end,4:12),1))
end
~~~

The four rows per draw are component ridge before and after fitting, followed by pooled initialization before and after fitting. The binary fields are `pooled` and `optimized`. A zero in `converged` for the initializer means there has been no MSN update yet. Both optimization runs use the same unmodified MSN11 objective and all 189 observed edges. The comparison fixes both penalties at 0.0001 and the mixture at 0.5. We explored solver settings on the initial five draws. The additional 20 draws use the frozen settings. No test indicators, targets for new rows or true coefficients enter training or candidate selection.

`start='pooled'` is an optional initializer for small regression problems with explicit graph links and `intercept=false`. It restricts training coefficients to be constant in each observed component while constructing the start. Then the fusion term vanishes. If component c has size n_c and coefficient vector U_c, the remaining smoothed MSN11 penalty at mixture 0.5 and equal weights is proportional to the sum over features j of sqrt(sum_c n_c |U_jc| + 1e-6), up to a constant. The initializer generates candidate supports using reweighted proximal steps on this restricted problem. It refits each support by least squares and compares them by corrected AIC (AICc) with the residual variance counted as one parameter. A greedy pass tests deleting terms. A second pass also tests sharing a same-sign coefficient for the same feature across components. Only changes that lower training AICc are accepted. This last step adds a sharing mechanism across disconnected components. Frequent refits make it unsuitable for very wide problems. The final per-sample solve releases all these constraints.

Mean results from the additional 20 draws in Octave 9.4 follow.

| Start | Stage | Row F1 | Entry F1 | Link F1 | Shared F1 | Relative coefficient error | Test RMSE | Test MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Component ridge | Initial | 0.8472 | 0.5338 | 1.0000 | 0.1402 | 0.3655 | 1.9121 | 1.4110 |
| Component ridge | MSN11 | 0.8491 | 0.5447 | 0.9779 | 0.2021 | 0.3411 | 1.9118 | 1.4014 |
| Pooled | Initial | 0.9143 | 0.8585 | 1.0000 | 0.8057 | 0.0828 | 1.9178 | 1.3035 |
| Pooled | MSN11 | 0.9143 | 0.7712 | 0.9927 | 0.5831 | 0.0898 | 1.9113 | 1.3013 |

Both starts already recover all hidden sample links here because the observed graph has three connected components on every draw. The pooled start accounts for much of the difference in structure, and the MSN update weakens its shared-coefficient recovery. Both runs lowered their own starting objectives in all 20 cases, with 18 and 19 fits reaching the relative tolerance, respectively. Validation RMSE rose from 1.9042 to 1.9284 between the two optimized fits. This experiment does not establish superiority over NetLasso or LocalLasso, or reproduce the normalized bars in Fig. 3.
