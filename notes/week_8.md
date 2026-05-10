# Week 8 Notes

## Lecture 1: Population Least Squares (Pop. LS)

### 1. Optimal Approximation
*   **Goal:** Approximate $Y$ using $x$ optimally.
*   **Objective:** Minimize the MSE: $\min_{m(x)} E[(Y - m(x))^2]$.
*   **Solution:** $m(x) = E(Y|x)$.

### 2. Linear Approximation in the Population
*   **Population Optimization:** $\beta = \arg\min_{b \in \mathbb{R}^p} E[(Y - x^T b)^2]$.
*   **Closed-form solution for $\beta$:** $\beta = (E[x x^T])^{-1} E[Yx]$.

### 3. Sample Estimation
*   **Estimator:** $\hat{\beta} = \left(\frac{1}{n} \sum_{i=1}^n x_i x_i^T\right)^{-1} \left(\frac{1}{n} \sum_{i=1}^n x_i Y_i\right) = (X^T X)^{-1} X^T Y$.

### 4. Asymptotic Properties and Inference
*   **Consistency (LLN):** $\hat{\beta} \xrightarrow{p} \beta$.
*   **Distribution (CLT):** $\sqrt{n}(\hat{\beta} - \beta) \xrightarrow{d} N(0, B^{-1} M B^{-1})$.
    *   **Bread ($B$):** $E[x x^T]$.
    *   **Meat ($M$):** $E[e^2 x x^T]$.
*   **Sandwich Formula:** $\widehat{Var}(\hat{\beta}) = \frac{1}{n} \hat{B}^{-1} \hat{M} \hat{B}^{-1}$.

### 5. Relationship to Homoscedastic Linear Model (HLM)
*   Under HLM, $M = \sigma^2 B$, so the sandwich formula simplifies to $\sigma^2 B^{-1}$, highlighting Pop. LS as a broader generalization handling heteroscedasticity.
