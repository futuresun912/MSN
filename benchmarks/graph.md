# Sparse structure on small regression graphs

The original MSN11 fit, a block update with the same objective and a separate model-selection step answer different questions. Each is reported separately. The defaults of `msn_fit` and the Weber prediction rule are unchanged.

## Fitting and auditing the block update

~~~matlab
addpath('benchmarks')
[~,example] = msn_recovery(1);
X = example.X;
y = example.y;
o = struct('k',1,'p',1,'intercept',false,'standardize',false, ...
    'start','zero','lambda1',1e-4,'lambda2',1e-4,'mu',.5, ...
    'edges',example.edges,'maxIter',30,'coarseIter',160);
m = msn_fit(X,y,o);
disp(m.info.coarse)
s = msn_structure(m);
disp([s.zeroRows s.zeroEntriesInActive])
~~~

A positive `coarseIter` enables a second search for single-partition MSN11 regression with a nonempty graph and positive edge weight. It supports at most 512 training samples and 128 retained coefficient rows including the optional intercept. The implementation uses a sparse adjacency product and a block Gram matrix. Larger graphs should use the ordinary solver.

The extra search starts at zero regardless of the regular initialization. It ties sample coefficients within components of the subgraph of edges participating in triangles. When no edge participates, it skips the search. Every original link still contributes to the objective. Let block c have size n_c and coefficient vector U_c. A feature row has norm sum_c n_c |U_jc|. Each block pair contributes its original total edge multiplicity times the penalty on the L1 distance between its vectors. An intercept is exempt from feature penalization.

The compressed solver evaluates initial penalty slopes at the first loss step so the large slope at an all-zero row need not prevent movement. It uses reweighted absolute-value updates, a sweep over the sorted zero and neighboring coefficient values, and restarted momentum. A final pass tests deleting each nonzero feature row. Individual iterates can increase the objective. Only the best proposal after this pass is expanded and compared with the unrestricted fit, using all original edges and the same smoothed, profiled criterion as [the main solver](../private/msn_solve.m).

- `m.info.iterations` counts unrestricted iterations. The additional work is in `m.info.coarse.iterations`. The latter can stop after two relative objective changes below 1e-8 following at least five steps. A skipped search has zero steps and a NaN candidate objective.
- A strictly lower finite value adds one entry to the objective trace and updates all norms. An accepted proposal clears the previous point's stability and convergence flags. A rejected proposal leaves the original coefficients and trace intact. See `unrestrictedObjective`, `unrestrictedStable`, `candidateObjective` and `accepted` under `m.info.coarse`.
- The comparison gives no certificate of stationarity or global optimality. A lower objective does not ensure better support or prediction. A contracted block can force a whole cluster to share coefficients. The graph is an important source of information.

### Optional training-only refit

For a small, single-partition MSN11 linear regression graph without an intercept, pass the targets in the **same order as the training rows**.

~~~matlab
m = msn_fit(X,y,o);
[refitted,q] = msn_refit(m,y);
separate = msn_refit(m,y,false);
pred = msn_predict(refitted,Xnew);
~~~

This is a separate least-squares estimator. The base solver, its objective history and its stop flag stay in `m`. The output retains the training transform, feature support, graph and prediction rule. It stores updated norms for `msn_structure` and records the selection summary in `refitted.info.refit`.

1. Cut unique training edges whose fitted Euclidean coefficient jump exceeds four times the median jump, with a numerical floor of `sqrt(eps)*norm(W,'fro')`. If a component has fewer than four samples, increase the threshold to the larger of twice its current value and the next jump until all local models can evaluate at least one predictor. An originally undersized component raises an error.
2. Within each inferred component, search least-squares subsets by adding one column at a time. Keep up to eight distinct supports with the lowest residual sums of squares at each size. Choose the size by corrected Akaike information criterion (AICc), including the empty model. With `p` coefficients and one residual variance the criterion is `n*log(RSS/n)+2*(p+1)*n/(n-p-2)`. A numerical floor treats roundoff-level residuals as ties on fit.
3. Refit jointly. Repeatedly take the single deletion or same-feature, same-sign equality that most reduces global AICc. Stop when no move reduces it. Passing `false` disables the equality moves. In both cases components can retain different supports.

The implementation bounds subset search at 256 training rows and 64 retained features. The beam and greedy updates can miss the best model. AICc counts fitted terms and residual variance, without charging for the inferred partition or the search. It is a selection heuristic. Use held-out data for prediction comparisons. The graph can itself encode much of the grouping. Equality across disconnected components, exact zeros introduced by subset selection and any resulting gains belong to this extension.

Pass `msn_refit(m,y,true,false)` to retain the original connected components without cutting any edges. This control ignores the fitted jumps and uses the same transformed features and subset search.

## Reproducible comparisons

~~~matlab
addpath('benchmarks')
[a,names,variants] = msn_graph_recovery(34001:34030,'masked','graph-masked.csv');
b = msn_graph_recovery(34001:34030,'bridged','graph-bridged.csv');
c = msn_graph_recovery(33001:33030,'orthogonal','graph-orthogonal.csv');
~~~

Choose new CSV paths or omit them. In memory column 2 indexes `variants`. CSV files use the variant names. MATLAB and Octave generate different draws with the same seed. The values below are means from single-threaded GNU Octave 9.4. The principal settings were explored on the five original development draws and seeds 21001–21020. An intermediate check on 31001–31030 and 32001–32030 motivated the whole-row deletion pass. The final comparison uses different seeds. No true support, test targets or latent group labels enter fitting.

The masked study follows the [Section 7.1 reconstruction](synthetic.md). The bridged stress test uses the same draws and adds a random link between each consecutive pair of observed components to form one connected graph. All observed edges, including extra bridges, are excluded from the link and sharing evaluations. The orthogonal design follows the [controlled mechanism check](evidence.md) and measures all pairs. It has no test set. These are additional experiments. The paper supplies neither its exact draws nor numerical F1 targets for Fig. 3.

### Masked graph

The zero, ridge and pooled baselines use the earlier solver with a 500-step cap. The matched variant adds up to 160 compressed iterations to the zero baseline. The faster variant uses a 30-step unrestricted cap followed by the same optional 160 steps. The refits reuse that faster model. All use equal penalties 0.0001 except the stronger pair at 0.001. The mixture is 0.5 throughout.

| Method | Row F1 | Entry F1 | Hidden link F1 | Shared F1 | Relative coefficient error | Test RMSE | Test MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero start | 0.8411 | 0.5064 | 0.0812 | 0.0596 | 0.8766 | 1.9501 | 1.5323 |
| Ridge start | 0.8462 | 0.5067 | 0.2261 | 0.1181 | 0.7184 | 1.8240 | 1.4168 |
| Earlier pooled start | 0.9381 | 0.7782 | 0.9969 | 0.4328 | 0.0926 | 1.8770 | 1.2945 |
| Matched block update | 0.8841 | 0.6205 | 1.0000 | 0.2543 | 0.1669 | 1.8992 | 1.3229 |
| Faster update, zero or ridge | 0.8841 | 0.6205 | 1.0000 | 0.2543 | 0.1669 | 1.8992 | 1.3229 |
| Stronger penalties with update | 0.9450 | 0.7938 | 1.0000 | 0.3354 | 0.0879 | 1.8795 | 1.2948 |
| Refit without merging | 0.9640 | 0.9359 | 1.0000 | 0.4467 | 0.0479 | 1.8859 | 1.2907 |
| Refit with merging | 0.9654 | 0.9330 | 1.0000 | 0.8178 | 0.0446 | 1.8847 | 1.2904 |

The matched proposal lowered the objective in all 30 trials. Mean fitting times were 146 ms for the zero baseline, 179 ms for the matched update, 49 ms for the faster update, 83 ms including the refit and 303 ms for the previous pooled start. These are local timings with a warm-up, excluding prediction. The speed gain requires reducing the unrestricted budget. The faster zero and ridge starts accepted the same proposed model on every draw. The refit improved coefficient recovery over the pooled start with slightly higher test RMSE. The latent group of a new Gaussian feature vector is independent of its features.

### Attribution and strict metrics

Entry, link and shared F1 above use the [relative cutoffs](synthetic.md). The additional exact entry F1 uses literal nonzeros. Local zero recall counts a correct zero only within a feature that is active in both the truth and the estimate, divided by all true zeros within truly active features. Deleting a feature wholesale earns no credit. The signal deletion rate counts exact zeros at true nonzeros. Strict shared F1 requires equal nonzero estimates in distinct fitted columns for pairs from different true groups. Shared zeros never count. There is no thresholding of the prediction coefficients.

| Masked graph | Exact entry F1 | Local zero recall | Signal deletion | Strict shared F1 |
| --- | ---: | ---: | ---: | ---: |
| Zero start | 0.5009 | 0.0241 | 0.0256 | 0.0000 |
| Matched update | 0.5246 | 0.0574 | 0.0289 | 0.0000 |
| Stronger penalties with update | 0.6733 | 0.2722 | 0.0911 | 0.0000 |
| Refit without merging | 0.9359 | 0.9204 | 0.0556 | 0.0000 |
| Refit with merging | 0.9330 | 0.9167 | 0.0556 | 0.8178 |

The masked graph already reveals the three components. Direct component subset selection with merging matched the refit here. The original penalty never compares disconnected groups directly. On the connected perturbation, the no-cut control's entry F1 fell to 0.4544 with strict shared F1 of zero. Cutting fitted jumps restored 0.9330 and 0.8178. This remains a favorable graph, since the added bridges do not participate in triangles. The single-component control had lower test RMSE (1.8121 versus 1.8847) and higher MAE (1.4166 versus 1.2904).

In the orthogonal check the original 0.001 setting gave exact entry F1 of 0.9075. The matched block update decreased it to 0.8744 while preserving correct local zero recall of only 0.0333. With both penalties at 0.03 the ordinary zero-start solver stayed at zero, while the block search reached 0.9727 entry F1, 0.7000 local zero recall and 0.4667 strict shared F1. Relative coefficient error rose from 0.0197 at the original baseline to 0.0310. The separate refit at the original setting obtained 0.9970, 0.9667 and 0.9333 on those three structural metrics. These controls distinguish the effects of stronger regularization, the search and the extra equality constraints.

In the CSV, missing objective values for refits and missing test scores for the orthogonal design are NaN. Zero step counts for refits mean the source model was reused. Their `fit_seconds` includes the source fit for each control, and `refit_seconds` is extra time. `blocks` counts proposed blocks for coarse fits and inferred components for refits. A zero block count indicates no block search.
