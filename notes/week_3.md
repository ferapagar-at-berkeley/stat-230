# Week 3 Notes

## Lecture 1: Geometric and Statistical Properties of OLS

### 1. Geometric Interpretation of OLS
*   **The Model:** $\vec{Y} = X\hat{\beta} + \hat{\varepsilon}$
*   **The Concept:** The fitted values $X\hat{\beta}$ represent the orthogonal projection of the response vector $\vec{Y}$ into the column space of $X$, denoted $C(X)$.
*   **The Hat Matrix ($H$):** 
    *   $\hat{Y} = HY = X(X^T X)^{-1} X^T \vec{Y}$
    *   $H = X(X^T X)^{-1} X^T$ (the "hat" matrix because it puts the hat on $Y$).
    *   $H$ is symmetric ($H = H^T$) and idempotent ($H^2 = H$).
*   **Residuals:** $\hat{\varepsilon} = (I-H)Y$. These are orthogonal to the column space of $X$.

### 2. Key Remarks and Special Cases
*   **Decomposition:** $\vec{Y} = \hat{Y} + \hat{\varepsilon}$ (the vector $\vec{Y}$ is the sum of its projection and the residual).
*   **Intercept Term:** If the matrix $X$ contains a column of 1s (an intercept), then the sum of residuals is always zero ($\sum \hat{\varepsilon}_i = 0$).
*   **Simplest Case:** If $X$ is just a column of 1s, the OLS estimator $\hat{\beta}$ is simply the sample mean $\bar{y}$.
*   **Non-Full Rank $X$:** If $X^T X$ is not invertible (not full rank), there are infinitely many choices for $\hat{\beta}$, but the fitted values $\hat{Y}$ remain unique.

### 3. The Gauss-Markov Probability Model
To understand the statistical properties, the lecture assumes:
*   $E[\vec{\varepsilon} | X] = 0$
*   $Cov(\vec{\varepsilon} | X) = \sigma^2 I_n$ (Homoscedasticity and no correlation between errors).
*   This implies $E[\vec{Y} | X] = X\beta$ and $Cov(\vec{Y} | X) = \sigma^2 I_n$.

### 4. Properties of Estimators (Expected Values and Covariances)
*   **Parameter Estimator ($\hat{\beta}$):**
    *   $E(\hat{\beta} | X) = \beta$ (Unbiased).
    *   $Cov(\hat{\beta} | X) = \sigma^2 (X^T X)^{-1}$.
*   **Fitted Values ($\hat{Y}$):**
    *   $E(\hat{Y} | X) = X\beta$.
    *   $Cov(\hat{Y} | X) = \sigma^2 H$.
*   **Residuals ($\hat{\varepsilon}$):**
    *   $E(\hat{\varepsilon} | X) = 0$.
    *   $Cov(\hat{\varepsilon} | X) = \sigma^2 (I-H)$.
*   **Correlation:** A key result is that $\hat{Y}$ and $\hat{\varepsilon}$ are **uncorrelated**.

### 5. Estimating the Error Variance ($\sigma^2$)
*   The sum of squared residuals (SSR) is $\hat{\varepsilon}^T \hat{\varepsilon} = Y^T (I-H) Y$.
*   By taking the expectation of the quadratic form: $E(\hat{\varepsilon}^T \hat{\varepsilon}) = \sigma^2 Tr(I-H) = \sigma^2 (n - p)$, where $n$ is the number of observations and $p$ is the rank of $X$.
*   **Unbiased Estimator for $\sigma^2$:**
    $$\hat{\sigma}^2 = \frac{\sum \hat{\varepsilon}_i^2}{n-p}$$

---

## Lecture 2: Gauss-Markov Theorem and Normal Linear Model

### 1. The Gauss-Markov Theorem
*   **Theorem**: Under the Gauss-Markov model ($E[\epsilon]=0, cov(\epsilon)=\sigma^2 I$), $\hat{\beta}$ is the **Best Linear Unbiased Estimator (BLUE)**.
*   **Criteria for BLUE**:
    1.  **Linear**: $\tilde{\beta} = AY$.
    2.  **Unbiased**: $E[\tilde{\beta}] = \beta \implies AX = I$.
    3.  **Best**: Smallest variance. $cov(\tilde{\beta}) - cov(\hat{\beta})$ is p.s.d.
*   **Proof Logic**:
    *   $cov(\hat{\beta}, \tilde{\beta} - \hat{\beta}) = 0$
    *   $cov(\tilde{\beta}) = cov(\hat{\beta}) + cov(\tilde{\beta} - \hat{\beta}) \ge cov(\hat{\beta})$.

### 2. Normal Linear Model (NLM)
*   **Assumption**: $\vec{Y} \sim N_n(X\beta, \sigma^2 I_n)$.
*   **Key Results**:
    1.  **Estimator Distribution**: $\hat{\beta} \sim N_p(\beta, \sigma^2 (X^T X)^{-1})$.
    2.  **Residual Distribution**: $\hat{\epsilon} \sim N_n(0, \sigma^2 (I - H))$.
    3.  **Variance Estimator**: $\frac{(n-p)\hat{\sigma}^2}{\sigma^2} \sim \chi^2_{n-p}$.
    4.  **Independence**: $\hat{\beta}$ and $\hat{\sigma}^2$ are independent.

### 3. Key Mathematical Formulas
*   **Condition for Unbiasedness**: $AX = I$
*   **OLS Hat Matrix ($H$)**: $H = X(X^T X)^{-1} X^T$
*   **Covariance of $\hat{\beta}$**: $cov(\hat{\beta}) = \sigma^2 (X^T X)^{-1}$
*   **Chi-squared Statistic**: $(n-p) \frac{\hat{\sigma}^2}{\sigma^2} \sim \chi^2_{n-p}$

---

## Lecture 3: Inference in the Normal Linear Model

### 1. Distribution of the Variance Estimator ($\hat{\sigma}^2$)
*   **Estimator Definition**: $\hat{\sigma}^2 = \frac{\hat{\epsilon}^T \hat{\epsilon}}{n-p}$
*   **Chi-Squared Distribution**: $\frac{\hat{\epsilon}^T \hat{\epsilon}}{\sigma^2} \sim \chi^2_{n-p}$.
*   **Pivotal Quantity**: 
    $$\frac{\hat{\sigma}^2}{\sigma^2} \sim \frac{\chi^2_{n-p}}{n-p}$$

### 2. Inference for General Scalar Parameters ($c^T \beta$)
*   **Distribution of the Estimator**: $c^T \hat{\beta} \sim N(c^T \beta, \sigma^2 c^T (X^T X)^{-1} c)$.
*   **The T-Statistic**: 
    $$\frac{c^T \hat{\beta} - c^T \beta}{\sqrt{\hat{\sigma}^2 c^T (X^T X)^{-1} c}} \sim t_{n-p}$$
*   **Confidence Interval (CI)**: 
    $$c^T \hat{\beta} \pm t_{n-p}^{1-\alpha/2} \cdot SE(c^T \hat{\beta})$$
    where $SE(c^T \hat{\beta}) = \sqrt{\hat{\sigma}^2 c^T (X^T X)^{-1} c}$.

### 3. Inference for General Vector Hypotheses ($C\beta = \vec{a}$)
*   **Hypothesis**: $H_0: C\beta = \vec{a}$, where $C \in \mathbb{R}^{l \times p}$ is a full-rank matrix ($rank(C) = l \le p$).
*   **The F-Statistic**: 
    $$F = \frac{(C\hat{\beta} - \vec{a})^T [C(X^T X)^{-1} C^T]^{-1} (C\hat{\beta} - \vec{a})}{l \hat{\sigma}^2}$$
*   **Distribution**: Under $H_0$, $F \sim F_{l, n-p}$.
