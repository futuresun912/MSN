# Full-width MSN22 with a consensus certificate

For small connected graphs with strong fusion, a single parameter vector may solve the full convex problem. Enable this optional check using

~~~matlab
o = struct('task','classification','consensus',true, ...
    'lambda1',.01,'lambda2',.01,'mu',.8);
m = msn_fit(X,y,o);
disp(m.info.consensus)
~~~

Use a single partition, unanchored MSN22, both scale families free, no feature cap or support restriction and a mixing weight strictly between zero and one. All original columns enter preprocessing, graph construction and optimization. This check leaves the objective unchanged. A fully fused result tests global feature removal. It provides no evidence of sample-specific sparsity or local prediction gains.

## Primal candidate

With samples in columns, let $B$ denote the sample-by-edge incidence matrix, $c$ the row cost and $e_j$ each edge cost including repetitions. Setting every coefficient vector to $b$ removes all edge differences. The row penalty becomes $c\sqrt{n}\sum_f |b_f|$, excluding an optional intercept. The candidate solves this pooled lasso with squared or logistic loss, using active-set Newton steps. Each step checks gradients on every feature. No feature ranking or downstream subset refit is used.

## A lower bound over all sample-specific matrices

For a vector of loss dual variables $a$, write $G_i = a_i X_i$ for each sample column. Find a matrix $U$ with each column norm at most $e_j$ and a matrix $Q$ with each row norm at most $c$, with a zero intercept row, satisfying

$$
G + UB^T + Q = 0.
$$

These conditions make the sum of the linear loss minorant and the two penalty minorants constant over *all* coefficient matrices, including ones that vary between samples. For mean half squared error the constant is $-a^T y-n\lVert a\rVert^2/2$. For mean logistic loss it is the mean binary entropy of $p=y+na$, provided $0\le p_i\le 1$. Both follow from the convex conjugate of the corresponding loss. Subtracting this lower bound from the candidate objective bounds primal suboptimality.

The routine starts from loss derivatives at $b$. It uses the row-ball radius left after cancelling row means to cancel part of each centered gradient. A grounded, weighted graph Laplacian routes the remaining centered gradients. The code recomputes the intercept loss dual from the actual flow, then computes row duals from the stationarity equation. A common scale enforces all ball constraints. Reweighting discourages congested edges. The lower bound uses the resulting feasible dual regardless of how the flow was found.

## Limits and interpretation

The candidate must be no worse than the initializer and have a relative dual gap at most the smaller of `gapTol` and 1e-6. The gap is a floating-point estimate divided by the candidate objective floored at machine epsilon. It does not bound the distance between model coefficients or guarantee unique support or predictive accuracy. On acceptance the trace records one outer move. Convergence is determined by the dual gap, with `objectiveStable=false`. See `newtonSteps` and `flowSteps` for the actual work.

The check uses at most 256 samples, 2^23 entries in the edge dual, 128 active unknowns, the smaller of 300 and `maxIter` Newton iterations, and eight flow trials. On failure, disconnected graphs, or excessive size, the ordinary solver resumes from the original start with its own iteration budget. Candidate diagnostics remain under `info.consensus`. Failed candidate gaps do not certify the final fit. The check can increase total time on unfused problems.

## Matched Colon comparison

~~~matlab
addpath('benchmarks')
rows = msn_full_width('data','full-width.csv');
~~~

This compares the original finite-budget solver and the optional certificate for the same full-width objective, preprocessing, graph and initialization, with neither anchor nor pre-screening. The setting above is one point of the grid in the text of Section 7.2.6, chosen during development after exploratory runs. The Figure 4 caption lists a different lambda sequence. Both variants use five reconstructed splits. Timing excludes prediction. An undefined relative gap in this CSV means no certificate was accepted. Inspect objective and accuracy separately. The original algorithm can stop early and need not solve the same problem to the same tolerance.
