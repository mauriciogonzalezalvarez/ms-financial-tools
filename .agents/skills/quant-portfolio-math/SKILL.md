---
name: quant-portfolio-math
description: Quantitative finance formulations, numerical guardrails, and literature references for portfolio rebalancing, Monte Carlo simulation, Markowitz efficient frontier, Risk Parity (ERC), HRP, and Black-Litterman inside ms-financial-tools.
---

# Quantitative Portfolio Math Skill

Use this skill whenever adding, reviewing, or debugging quantitative formulas in `src/ms_financial_tools/domain/`.

## Literature & References
- **Markowitz (1952)**: *Portfolio Selection*, Journal of Finance 7(1), 77–91.
- **Sharpe (1966 / 1994)**: *The Sharpe Ratio*, Journal of Portfolio Management.
- **Ledoit & Wolf (2004)**: *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*, J. Multivariate Analysis 88(2), 365–411.
- **He & Litterman (1999)**: *The Intuition Behind Black-Litterman Model Portfolios*, Goldman Sachs.
- **Idzorek (2005)**: *A Step-by-Step Guide to the Black-Litterman Model* (confidence-to-Omega mapping).
- **Maillard, Roncalli & Teïletche (2010)**: *The Properties of Equally Weighted Risk Contribution Portfolios*, J. Portfolio Management.
- **López de Prado (2016)**: *Building Diversified Portfolios that Outperform Out-of-Sample* (HRP), J. Portfolio Management 42(4), 59–69.

## Core Formulations
1. **Portfolio Return & Risk**: $R_p = w^T \mu$, $\sigma_p = \sqrt{w^T \Sigma w}$.
2. **Sharpe Ratio**: $\mathrm{SR}(w) = \frac{w^T \mu - r_f}{\sqrt{w^T \Sigma w}}$.
3. **GBM Step (Correlated Assets)**: $r_t = (\mu - \frac{1}{2}\mathrm{diag}(\Sigma))\Delta t + \sqrt{\Delta t}\,L z_t$, with $L L^T = \Sigma$.
4. **Black-Litterman Posterior**:
   - Implied equilibrium excess returns: $\Pi = \delta \Sigma w_{mkt}$.
   - Idzorek uncertainty: $\Omega_{kk} = \frac{1 - c_k}{c_k} (p_k^T \tau \Sigma p_k)$.
   - Posterior excess returns: $\mu_{BL} = [(\tau \Sigma)^{-1} + P^T \Omega^{-1} P]^{-1}[(\tau \Sigma)^{-1}\Pi + P^T \Omega^{-1} Q]$.
5. **HRP Distance**: $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$, quasi-diagonalization + inverse-variance recursive bisection.

## Numerical & Domain Guardrails
- **Monetary precision**: Always use `Decimal` inside `domain/portfolio/` (`Stock`, `Portfolio`, `rebalance`).
- **Covariance conditioning**: Always pass covariance matrices through `repair_psd()` (eigenvalue clipping to `min_eigenvalue >= 1e-8`) before Cholesky factorization or optimization.
- **Default shrinkage**: Prefer `ledoit_wolf` over raw sample covariance when `T / N` is small.
- **Box feasibility**: Validate `min_weight * N <= 1 <= max_weight * N` before calling SLSQP.
- **Reproducibility**: Every Monte Carlo run must accept an explicit `seed` (`np.random.default_rng(seed)`).
- **No silent clamping**: Invalid weights, negative prices, or non-finite numbers must raise `DomainValidationError`.
- **Tail-risk convention**: Express `VaR` and `CVaR` as positive magnitudes of potential loss.
