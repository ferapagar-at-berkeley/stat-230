# Week 5 Notes

## Lecture 1: The Frisch-Waugh-Lovell (FWL) Theorem

### 1. Setup and Partitioning
*   **Full Model (Long Regression):**
    $$Y = X\hat{\beta} + \hat{\epsilon} = X_1\hat{\beta}_1 + X_2\hat{\beta}_2 + \hat{\epsilon}$$
    *   $X = (X_1, X_2)$, where $X_1$ is $n \times k$ and $X_2$ is $n \times l$.
*   **Short Regression:**
    $$Y = X_2\tilde{\beta}_2 + \tilde{\epsilon}$$
    *   Under what conditions are $\hat{\beta}_2$ and $\tilde{\beta}_2$ equal? (Generally, they are not unless $X_1$ and $X_2$ are orthogonal).

### 2. The Frisch-Waugh-Lovell (FWL) Theorem
The theorem provides an explicit formula for $\hat{\beta}_2$ using the **Hat Matrix** $H_1 = X_1 (X_1^T X_1)^{-1} X_1^T$.

*   **Theorem Formula:**
    $$\hat{\beta}_2 = [X_2^T (I_n - H_1) X_2]^{-1} X_2^T (I_n - H_1) Y$$
*   **Key Interpretations:**
    1.  **Partial Regression on $X_2$:** Let $\tilde{X}_2 = (I_n - H_1) X_2$. Then $\hat{\beta}_2$ is the coefficient from regressing $Y$ on $\tilde{X}_2$.
    2.  **Double Residual Regression:** Let $\tilde{Y} = (I_n - H_1) Y$. Then $\hat{\beta}_2$ is the coefficient from regressing $\tilde{Y}$ on $\tilde{X}_2$.

### 3. Standard Errors and Covariances
*   **Homoscedastic Case (NLM):**
    $$\hat{V}_2 = \frac{n-l}{n-p} \tilde{V}_2$$
*   **Heteroscedasticity-Robust Case (EHW):**
    $$\hat{V}_2^{EHW} = \tilde{V}_2^{EHW}$$

---

## Lecture 2: FWL Applications, QR Decomposition, and Partial Correlation

### 1. Applications of FWL and Orthogonality
*   **Key Corollary**: If $X_1$ and $X_2$ are orthogonal ($X_1^T X_2 = 0$), then the multiple regression coefficients $\hat{\beta}_2$ are identical to the simple regression coefficients obtained by regressing $Y$ on $X_2$ alone.

### 2. Gram-Schmidt Process & QR Decomposition
*   **Gram-Schmidt Process**: A method to orthogonalize columns of $X$:
    *   $\vec{U}_1 = \vec{X}_1$
    *   $\vec{U}_k = \vec{X}_k - \sum_{j=1}^{k-1} \text{proj}_{U_j}(\vec{X}_k)$
*   **QR Decomposition**: Any full-rank matrix $X$ can be decomposed as $X = QR$, where $Q$ is orthonormal and $R$ is upper triangular.

### 3. Computational Advantages
*   **Coefficient Calculation**: $\hat{\beta} = R^{-1} Q^T Y$.
*   **Backsolving**: Instead of matrix inversion, we solve $R \hat{\beta} = Q^T Y$ using back-substitution, which is faster and more stable.

### 4. Partial Correlation
*   **Definition**: The partial correlation $\hat{\rho}_{yx|w}$ measures the strength and direction of the linear relationship between $x$ and $y$ after "controlling for" $w$.
*   **Procedure**:
    1.  Regress $y$ on $w$ to get residuals $\hat{\epsilon}_y$.
    2.  Regress $x$ on $w$ to get residuals $\hat{\epsilon}_x$.
    3.  $\hat{\rho}_{yx|w} = \text{corr}(\hat{\epsilon}_x, \hat{\epsilon}_y)$.
*   **Key Formula**: 
    $$\hat{\rho}_{xy|w} = \frac{\hat{\rho}_{xy} - \hat{\rho}_{yw} \hat{\rho}_{xw}}{\sqrt{1 - \hat{\rho}_{yw}^2} \sqrt{1 - \hat{\rho}_{xw}^2}}$$
