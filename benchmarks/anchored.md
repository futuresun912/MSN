# Anchored MSN22

[Prepare the datasets](datasets.md) first. Run these commands from the project root.

~~~matlab
addpath('benchmarks')
run_msn('data','logs-anchored','split',{},'anchored')
run_msn('data','logs-anchored','grouped',{},'anchored')
~~~

~~~sh
python3 benchmarks/summarize.py --logs logs-anchored --out results-anchored
~~~

For a single example use `[rows,bounds]=benchmark_msn('data','sarcos','split',1,'anchored')`. Output columns in bounds are the quadratic weight, absolute upper bound, relative upper bound and the objective stability flag. For a custom dataset, call `[model,initial]=msn_select(Xtrain,ytrain,Xvalid,yvalid,'regression','anchored')`. No test data enter this function.

## Objective and stopping rule

The paper's MSN22 objective is denoted by $F(W)$. Given the initial coefficient matrix $W_0$, we solve

$$
F_\eta(W)=F(W)+\frac{\eta}{2}\lVert W-W_0\rVert_F^2.
$$

Here $\eta$ equals the dimensionless option `anchor` times the loss gradient Lipschitz bound, floored at $10^{-10}$ before multiplication. The bound is the maximum squared norm of an augmented training example divided by the training size, multiplied by 1/4 for logistic loss. The anchor includes local intercepts. This regularizer changes the fitted problem. The classic solver keeps $\eta=0$.

Let $B$ be the incidence matrix, $L$ the loss, $U$ a feasible fusion dual matrix and $Q$ a feasible row dual matrix. Each column of $U$ lies in the Euclidean ball specified by the corresponding edge penalty including its multiplicity. Each feature row of $Q$ lies in the ball specified by the row penalty. The bias row of $Q$ is zero. Denote the sum of the two group penalties by $P(W)$. At the candidate $W$ set

$$
R=\nabla L(W)+UB^T+Q+\eta(W-W_0).
$$

Convexity gives a global linear lower bound on the loss at $W$. The feasible dual matrices give a linear lower bound on the penalty. Keeping the anchor quadratic exactly and minimizing the resulting lower bound gives

$$
F_\eta(W)-\min F_\eta \le P(W)-\langle U,WB\rangle-\langle Q,W\rangle
+\frac{\lVert R\rVert_F^2}{2\eta}.
$$

For fixed $U$, the minimizing row dual is the projection of $\eta W_0-\nabla L(W)-UB^T$ onto the row balls. The computation uses the adjoint $UB^T$ to avoid allocating a full difference array. It clips negative round-off in the slack terms to zero. These are floating-point estimates of a mathematical bound.

The relative bound divides the absolute bound by the larger of the current objective and machine epsilon. Stopping requires two small consecutive relative objective changes and the relative bound below or equal to `gapTol`. Both tolerances default to 0.0001. The diagnostic runs periodically once the objective stabilizes and always at the last step. An iteration cap can still terminate the solver before both criteria hold.

## Validation and sparsity

The [selection code](msn_select.m) uses an anchor of 0.1. The classic grid stays intact for the default profile. Both profiles use training-only transforms, build graphs only on training points, and use one validation score per candidate.

- **Colon** uses the same preset of 128 screened genes and no validation labels.
- **Text classification** compares 512 and 384 retained terms. The second candidate uses ridge 10. Both penalties are 0.0001. These models store the full-width coefficient matrix sparsely. Text fits use `accelerate=true`. After 20 steps this reduces the primal step, increases the dual step and changes the extrapolation weight to reduce residual edge slack. The stopping bound remains the same. Text has a cap of 200 iterations. The other anchored fits use a cap of 120.
- **Regression** adds a ninth candidate using the asinh feature map, a global ridge fit with penalty equal to the training size and both MSN penalties set to 0.001. This expresses ridge regression in units of average squared loss and provides a strongly shrunk model for heterogeneous populations.
- After full-width regression selection, sort the fitted rows by Euclidean norm and refit the model on 90%, 75% and 50% of the input features, rounding counts down. Each refit rebuilds the graph and the warm start. Choose the smallest support with mean validation RMSE and MAE within 0.5% of the best combined validation cost. Full width remains eligible. The rule does not guarantee a particular test error or enforced sparsity level.

`screened_features` counts features entering the final fit. `mean_active_rows` counts nonzero feature rows after solving. The difference distinguishes support restriction from zeros produced by the optimizer. Near-zero and near-fusion diagnostics remain separate. Search time includes the full-width selection and all refits. The published scores enter reporting only.
