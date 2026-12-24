# Feasibility before interpretation

## A common checkpoint

Store the pre-update probabilities, parameter coordinates, moments, optimizer age, schedule position and batch identity. A branch starts with the same training example. Resetting moments restarts bias correction while the learning-rate schedule continues at the original step [@kingma2015; @reddi2018].

Compare allocation from logits or roots with each of the two probability directions. Compute each finite proposal before imposing constraints. The sign of a stored root coordinate matters because a root and its negative encode the same probability but require reflected momentum to preserve future dynamics.

## How much of a proposal is feasible?

For a row direction $d$ with zero sum and unit total variation, the largest nonnegative step is the standard simplex trust-region capacity

\begin{equation}\label{eq:capacity}
c(p,d)=\min_{i:d_i<0}\frac{p_i}{-d_i}.
\end{equation}

\begin{proposition}\label{prop:capacity}
Let $p\in\Delta^{K-1}$ and let $d$ have zero sum and unit total variation. Then $p+a d\in\Delta^{K-1}$ for every $a\in[0,c(p,d)]$, and $p+a d\notin\Delta^{K-1}$ for every $a>c(p,d)$. The boundary value $c(p,d)$ is attained by at least one coordinate $i$ with $d_i<0$ whenever $d$ has a negative component.
\end{proposition}

The proposition is immediate from linearity of the simplex constraints: sums remain one because $\sum_i d_i=0$, and nonnegativity holds exactly until the first coordinate reaches zero. It also shows why a common capacity across two directions gives the largest shared step inside the intersection of two row-wise trust regions. When $d_i\ge0$ for all $i$, the feasible step is unbounded above, but a zero-sum unit-TV direction with nonnegative coordinates must be identically zero; hence every nontrivial row policy has a finite capacity.

If either proposal has negligible movement, omit that row from both direction comparisons. Use the smaller capacity across directions, reserve numerical slack and redistribute the remaining requested budget over eligible rows. A constrained logit control can therefore differ from ordinary Adam [@amari1998; @montufar2014]. The capacity depends on the current probability table, so a row that is feasible early in training can become infeasible later.

The repeated replay arms use a separate row-rate solver. It seeks a specified movement along a root update, whose achievable distance can depend on the step length nonlinearly. Report departures from target amounts directly rather than treating every completed trajectory as a successful match. A matched budget only bounds the total mass moved; it does not fix which destinations receive or lose that mass.

{{EXP_MOVEMENT}}

*Archived replay diagnostics. A miss exceeds $10^{-10}$ TV in a row. Error is the sum of absolute row shortfalls and excesses divided by total requested movement, averaged over fits.*

Repair directs unmet movement to rows with spare capacity. It simultaneously improves total matching and alters allocation. The original and repaired contrasts should be read together. Neither is a controlled test of clone identity: changing which row receives mass changes that row's future gradient, moment updates and posterior beliefs, so downstream differences can compound even when the one-step proposal is held as close as possible.

## Coupling and matching

A common feasible set can be imposed by choosing the lower of the two row capacities and redistributing the deficit. This preserves the total requested movement, but it changes the profile of both learners; it is not a pure "same step" intervention. In contrast, fixing one proposal and solving for a rate along the other's parameter direction avoids importing a distant sign pattern into a barely changed row. We report both chord and rate constructions because they realize different finite transformations with the same local derivative at small steps [@bonnabel2013; @absil2008].
