# Local zeros and partially shared coefficients

Use these opt-in searches with a small, single-partition MSN11 regression graph. The default remains the original block sweep. No method here uses latent group IDs, true support sizes, a supplied number of groups or held-out responses to generate a solution.

~~~matlab
% Use raw training rows X, target vector y and observed training links E.
o = struct('k',1,'p',1,'mu',.5,'lambda1',1e-4,'lambda2',1e-3, ...
    'intercept',false,'standardize',false,'edges',E,'start','zero', ...
    'maxIter',30,'coarseIter',160,'coarseGraph','diffusion', ...
    'coarseSearch','shared','shareTol',.1);
m = msn_fit(X,y,o);
disp(m.info.coarse)
s = msn_structure(m);
~~~

## Choose which claim to test

| coarseSearch | Purpose | Assumptions |
| --- | --- | --- |
| standard | Previous proposal | Blockwise updates on the observed training graph |
| joint | Test simultaneous zeroing and fusion in the penalty itself | Same objective and graph, exact proximal step for a reweighted subproblem on up to four blocks |
| independent | Test sparsity with a search over supports | One free coefficient per selected feature and block, retaining the penalties on all observed edges |
| shared | Test whether same-feature equalities are useful | Start from the independent support and search additional equality constraints |

Two disconnected components can have the same nonzero coefficient without an edge between them. The MSN11 row term depends on the sum of their absolute values. It has no kink when two nonzero coefficients become equal. Consequently exact cross-component sharing found with the shared option is evidence about the constrained search. It cannot establish that the unrestricted penalty recovers these equalities by itself.

All modes use the [existing proposal and acceptance protocol](balance.md). The solver first fits the unrestricted model. It accepts a candidate only when its full smoothed objective is lower at the same penalties on all training edges, including repetitions. This check does not compare against other block proposals. A more constrained solution may have a higher objective than a less constrained block solution. There is no global certificate for this nonconvex fit.

## Joint proximal update

If there are links between at most four contracted blocks, the joint option minimizes a feature's quadratic proximal loss plus weighted absolute coefficients and weighted absolute differences. It enumerates subsets of blocks once. At a positive threshold t the superlevel set minimizes the cut weight plus the sum of aᵢ − zᵢ + t over selected vertices, where aᵢ is the absolute-value weight and zᵢ the unpenalized step. Submodularity allows comparison with subsets omitting each vertex. Repeating with −z gives the negative part. See [the cut solver](../private/msn_cut_prox.m). This is an exact small proximal update in floating point, within the existing approximate outer iteration. On larger or disconnected contractions the ordinary block code runs. Check `m.info.coarse.joint`.

## Penalized support search

For at most five blocks, 128 feature-block coordinates including any bias and at least four samples, [the pursuit solver](../private/msn_pursuit.m) works as follows.

1. Start from zero. Orthogonalize each inactive candidate against the selected design using QR. Correct the trial step for both penalties. Choose a direction only if the actual penalized objective decreases. Reject numerically dependent directions.
2. Try removing each selected term via projection in the loss metric. Follow the lowest penalized candidate. On each proposed subspace take at most five further penalized steps, accepting improvements. No final least-squares replacement is applied.
3. Select by training AICc using the subspace dimension plus one for noise variance. The growing path stops after four additions without a better score. Deletion can raise the penalized objective while lowering AICc. This is an approximate model-selection criterion. Adaptive searches and shrinkage complicate its effective degrees of freedom.
4. In shared mode, consider a merge only for two same-sign terms of the same feature. For the QR factor R of the current design, use the residual norm divided by the square root of the residual degrees of freedom, multiplied by the corresponding row norm of the inverse of R. Both estimates must exceed twice this noise scale in magnitude. Their absolute difference must be at most `shareTol` times the larger magnitude. The default 0.1 is a heuristic. Use 1 to remove the relative-distance restriction. The algorithm keeps a merge only if it lowers AICc. These checks do not constitute a statistical test of equality.

The coefficient basis changes during training. Inactive entries stay exactly zero and grouped terms have one common value. An intercept is eligible for selection and fusion but has no row penalty. The search budget counts visited subspaces and is capped by `coarseIter`. An unsupported contraction or an empty search falls back to the standard block proposal when possible. Inspect `info.coarse.pursuit` when present. Its first `forward` points grew the support. The first `separate` points also include deletions. The remaining points test sharing. A zero selected index indicates no viable pursuit proposal. The outer `accepted` flag refers to whichever proposal was evaluated. The optional [subset refit](graph.md) remains a separate estimator.

## Matched experiment

~~~matlab
addpath('tests','benchmarks')
test_msn
for design={'masked','noisy','near','opposite'}
    msn_sparse_study(49001:49030,design{1},['sparse-' design{1} '.csv']);
end
~~~

The four conditions reuse 30 seeds and the [Section 7.1 reconstruction](balance.md). The masked graph retains 189 of 315 links. The noisy graph adds 40 false cross-group links. All observed links are excluded from the pair scores. Two negative controls change the overlapping coefficients of the middle group by a factor of 1.25 or −1 while preserving support, features, noise and the masked graph. They have no truly shared nonzero coefficient. Both sharing F1 fields are undefined there. Divide false_ties by eligible_pairs for the fraction of unseen cross-group coordinate pairs with two true nonzero entries that were incorrectly tied. This excludes pairs where an entire fitted model is identical. Count all spurious ties using all_ties minus true_ties.

The matched, independent, shared and wide variants use identical data, graph, diffusion proposal, unrestricted solve and penalties (0.0001, 0.001). Wide changes only shareTol to 1. The previous three-point path and separate triangle-based subset refit are reference estimators with different settings. On noisy graphs the serial and joint variants both use 0.001 for each penalty. They isolate the proximal update. A zero term count on an ordinary fit indicates that no pursuit dimension was reported. selected_terms records the proposed dimension even if the full-graph check rejects it. Refit objectives are undefined. All reported test errors use uncalibrated K=10 Weber predictions. Prediction, exact sparsity and correct sharing measure different properties.

The settings were developed on other draws. They do not reproduce the original random samples or provide a numerical reference for the qualitative heatmaps in Figure 3. See also [the full-width MSN22 check](consensus.md), which tests a different, convex objective.
