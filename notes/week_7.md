# Week 7 Notes

## Lecture 1: Leverage

### 1. The Hat Matrix ($H$) and Leverage Score ($h_{ii}$)
*   **Definition:** The hat matrix is $H = X(X^T X)^{-1} X^T$.
*   **Leverage Score:** $h_{ii} = x_i^T (X^T X)^{-1} x_i$.

### 2. Properties of Leverage Scores
*   **Range:** $0 \leq h_{ii} \leq 1$.
*   **Sum of Leverage:** $\sum_{i=1}^n h_{ii} = \text{rank}(H) = p$.
*   **Average Leverage:** $p/n$.
*   **Weighting:** $\hat{y}_i = h_{ii} y_i + \sum_{j \neq i} h_{ij} y_j$.

### 3. Geometric Interpretation and Distance
*   **Mahalanobis Distance:** $h_{ii} = \frac{1}{n} + \frac{D_i^2}{n-1}$, where $D_i^2 = (x_i^* - \bar{x}^*)^T S^{-1} (x_i^* - \bar{x}^*)$.

### 4. Influence on Coefficients
*   **Formula:** $\hat{\beta} - \hat{\beta}_{(-i)} = \frac{1}{1-h_{ii}} (X^T X)^{-1} x_i e_i$.

---

## Lecture 2: Leave-One-Out (LOO) Diagnostics

### 1. The LOO Formula for $\hat{\beta}$
*   **Theorem:** $\hat{\beta}_{[-i]} = \hat{\beta} - \frac{1}{1-h_{ii}} (X^T X)^{-1} x_i \hat{\epsilon}_i$.
*   **Sherman-Morrison Formula:** Used to compute $(X_{[-i]}^T X_{[-i]})^{-1}$.

### 2. Predicted Residuals (LOO Residuals)
*   **Definition:** $\hat{\epsilon}_{(-i)} = Y_i - x_i^T \hat{\beta}_{[-i]}$.
*   **Theorem:** $\hat{\epsilon}_{(-i)} = \frac{\hat{\epsilon}_i}{1-h_{ii}}$.

### 3. Applications
*   **Recursive Least Squares:**
    $$\hat{\beta}_{n+1} = \hat{\beta}_n + \frac{1}{1 + x_{n+1}^T (X_n^T X_n)^{-1} x_{n+1}} (X_n^T X_n)^{-1} x_{n+1} (Y_{n+1} - x_{n+1}^T \hat{\beta}_n)$$
*   **PRESS Statistic:**
    $$PRESS = \sum_{i=1}^n \left( \frac{\hat{\epsilon}_i}{1-h_{ii}} \right)^2$$
*   **Cook's Distance ($D_i$)**:
    $$D_i = \frac{r_i^2}{p} \left( \frac{h_{ii}}{1-h_{ii}} \right)$$

---

## Lecture 3: Gauss Updating and Influence Measures

### 1. Gauss Updating Algorithm
*   **Key Formula:** $V_{(n+1)} = V_{(n)} - \left( \frac{1}{1 + x_{n+1}^T V_{(n)} x_{n+1}} \right) V_{(n)} x_{n+1} x_{n+1}^T V_{(n)}$
*   **Updating Coefficients:** $\hat{\beta}_{(n+1)} = \hat{\beta}_{(n)} + \gamma_{(n+1)} \hat{\epsilon}_{[-(n+1)]}$

### 2. Outlier Detection
*   **Standardized Residuals:** $standr_i = \frac{\hat{\epsilon}_i}{\hat{\sigma} \sqrt{1 - h_{ii}}}$
*   **Studentized Residuals:** $studr_i = \frac{\hat{\epsilon}_i}{\hat{\sigma}_{(-i)} \sqrt{1 - h_{ii}}} \sim t_{n-p-1}$

### 3. Influence Measures
*   **Cook's Distance:** $D_i = \frac{(\hat{\beta}_{(-i)} - \hat{\beta})^T (X^T X) (\hat{\beta}_{(-i)} - \hat{\beta})}{p \hat{\sigma}^2}$
*   **Thresholds:** $D_i > 1$ or $D_i > 4/n$.
