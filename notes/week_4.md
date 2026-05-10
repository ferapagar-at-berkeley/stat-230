# Week 4 Notes

## Lecture 1: General Vector Hypothesis and Prediction

### 1. General Vector Hypothesis ($C\beta = \vec{a}$)
*   **Definition**: Testing a hypothesis about a linear combination of coefficients.
    *   $C \in \mathbb{R}^{l \times p}$ is a matrix of constants with rank $l \le p$.
    *   $H_0: C\beta = \vec{a}$, where $\vec{a}$ is a vector of hypothesized values.
*   **Test Statistic (F)**:
    $$F = \frac{(C\hat{\beta} - \vec{a})^T [C(X^TX)^{-1}C^T]^{-1} (C\hat{\beta} - \vec{a})}{l \hat{\sigma}^2}$$
*   **Distribution**: Under $H_0$, $F \sim F_{l, n-p}$.

### 2. Prediction in the NLM
*   **Goal**: Predict the response $y_{n+1}$ for a new input vector $x_{n+1}$.
*   **Best Guess**: $\hat{y}_{n+1} = x_{n+1}^T \hat{\beta}$.
*   **Sources of Uncertainty**: Estimation Error ($\beta$) and Random Error ($\epsilon_{n+1}$).

### 3. Prediction Intervals (PI) vs. Confidence Intervals (CI)
*   **Confidence Interval for $E(y_{n+1})$**: Estimates the mean response.
*   **Prediction Interval for $y_{n+1}$**: Estimates the actual value. Accounts for variance of $\epsilon_{n+1}$.
*   **Standard Error for Prediction ($\hat{pe}_{n+1}$)**:
    $$\hat{pe}_{n+1} = \hat{\sigma} \sqrt{1 + x_{n+1}^T (X^T X)^{-1} x_{n+1}}$$
*   **PI Formula**:
    $$x_{n+1}^T \hat{\beta} \pm t_{n-p, 1-\alpha/2} \cdot \hat{\sigma} \sqrt{1 + x_{n+1}^T (X^T X)^{-1} x_{n+1}}$$

---

## Lecture 2: Heteroskedastic Linear Model (HLM)

### 1. Heteroskedastic Linear Model (HLM)
*   **Model**: $Y_i = x_i^T \beta + \epsilon_i$
*   **Expected Error**: $E(\epsilon_i) = 0$
*   **Heteroskedastic Variance**: $Var(\epsilon_i) = \sigma_i^2$
*   **Independence**: $\epsilon_i \perp \epsilon_j \quad \forall i \neq j$
*   **Comparison**: NLM $\subset$ Gauss-Markov $\subset$ HLM.

### 2. Inference and Uncertainty for $\hat{\beta}$
*   **Unknown Variance**: Must estimate the variance of $\hat{\beta}$.
*   **Unknown Distribution**: Rely on asymptotics ($n \to \infty$) and the Central Limit Theorem.

### 3. Derivation of the Sandwich Variance
*   $\hat{\beta} - \beta = B_n^{-1} \xi_n$, where $B_n = \frac{1}{n} \sum_{i=1}^n x_i x_i^T$ and $\xi_n = \frac{1}{n} \sum_{i=1}^n x_i \epsilon_i$.
*   $Cov(\xi_n) = \frac{M_n}{n}$, where $M_n = \frac{1}{n} \sum_{i=1}^n \sigma_i^2 x_i x_i^T$.
*   **Sandwich Variance Formula**: $Cov(\hat{\beta}) = \frac{1}{n} B_n^{-1} M_n B_n^{-1}$.

### 4. Robust Estimation (The "Sandwich" Estimator)
*   **Estimated $M_n$**: $\hat{M}_n = \frac{1}{n} \sum_{i=1}^n \hat{\epsilon}_i^2 x_i x_i^T$
*   **Robust Covariance Estimator**: $\widehat{Cov}(\hat{\beta}) = \frac{1}{n} B_n^{-1} \hat{M}_n B_n^{-1}$.

---

## Lecture 3: HLM and Asymptotic Inference

### 1. HLM Basics and Asymptotic Distribution
*   **Expected Value**: $E(\hat{\beta}) = \beta$ (OLS remains unbiased).
*   **Exact Covariance**: $Cov(\hat{\beta}) = (X^T X)^{-1} (X^T \Omega X) (X^T X)^{-1}$, where $\Omega = diag(\sigma_1^2, \dots, \sigma_n^2)$.
*   **Asymptotic Normality**: As $n \to \infty$, $\hat{\beta} \sim N\left(\beta, \frac{1}{n} B_n^{-1} M_n B_n^{-1}\right)$.

### 2. The Sandwich Variance Estimator
*   $\widehat{Cov}(\hat{\beta}) = (X^T X)^{-1} X^T \hat{\Omega} X (X^T X)^{-1}$

### 3. Practical Inference
*   **Confidence Intervals**: $c^T \hat{\beta} \pm z_{1-\alpha/2} \cdot \sqrt{c^T \widehat{Cov}(\hat{\beta}) c}$.
*   **Hypothesis Testing**: $t = \frac{c^T \hat{\beta} - b}{\text{std. error}}$.

### 4. Small Sample Adjustments (HC0 - HC4)
*   **HC0**: $\hat{\epsilon}_i^2$ (The original White estimator).
*   **HC1**: $\frac{n}{n-p} \hat{\epsilon}_i^2$ (Degrees of freedom adjustment).
*   **HC2**: $\frac{\hat{\epsilon}_i^2}{1-h_{ii}}$ where $h_{ii}$ is the leverage.
*   **HC3 & HC4**: Refinements for high-leverage points.
