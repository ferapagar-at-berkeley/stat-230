# Week 6 Notes

## Lecture 1: Simpson's Paradox, FWL, and F-Statistics

### 1. Simpson's Paradox & Partial Correlation
*   **Simpson's Paradox**: A trend appears in several groups of data but disappears or reverses when these groups are combined.
*   **Partial Correlation Formula**:
    $$\hat{\rho}_{XY|W} = \frac{\hat{\rho}_{XY} - \hat{\rho}_{YW}\hat{\rho}_{XW}}{\sqrt{1-\hat{\rho}_{YW}^2}\sqrt{1-\hat{\rho}_{XW}^2}}$$

### 2. Frisch-Waugh-Lovell (FWL) Theorem
*   **Theorem Steps**:
    1.  Project $X_1$ out of $Y$: $\tilde{Y} = (I - H_1)Y$.
    2.  Project $X_1$ out of $X_2$: $\tilde{X}_2 = (I - H_1)X_2$.
    3.  Regress $\tilde{Y}$ on $\tilde{X}_2$: $\hat{\beta}_2 = (\tilde{X}_2^T \tilde{X}_2)^{-1} \tilde{X}_2^T \tilde{Y}$.
*   **Centering Matrix**: If $X_1$ is the intercept, $(I - H_1)$ is the centering matrix $C_n$.

### 3. F-Statistics
*   **Hypothesis Testing**: Testing $H_0: C\beta = 0$.
*   **General F-Statistic Formula**:
    $$F = \frac{(C\hat{\beta})^T [C(X^T X)^{-1} C^T]^{-1} C\hat{\beta} / l}{\hat{\sigma}^2}$$
*   **RSS Comparison Interpretation**:
    $$F = \frac{(RSS_{red} - RSS_{full}) / l}{RSS_{full} / (n-p)}$$

---

## Lecture 2: ANOVA and Omitted Variable Bias

### 1. ANOVA Test for $\vec{\beta}_2 = \vec{0}$
*   **Test Statistic ($F_{ANOVA}$)**:
    $$F_{ANOVA} = \frac{(RSS_{red} - RSS_{full}) / l}{\hat{\sigma}^2}$$
*   **Equivalence**: $F_{ANOVA} = F_{Wald}$.

### 2. Omitted Variable Bias (Cochran's Formula)
*   **True Model**: $Y = X_1 \beta_1 + X_2 \beta_2 + \epsilon$
*   **Observed Model**: $Y = X_2 \tilde{\beta}_2 + \tilde{\epsilon}_2$
*   **X-on-X Regression**: $X_1 = X_2 \hat{\delta} + \hat{U}$
*   **Cochran's Formula**:
    $$\tilde{\beta}_2 = \hat{\beta}_2 + \hat{\delta} \hat{\beta}_1$$
*   **Conditions for Zero Bias**:
    1.  Orthogonality: $X_1$ and $X_2$ are orthogonal ($\hat{\delta} = 0$).
    2.  Irrelevance: $\hat{\beta}_1 = 0$.

---

## Lecture 3: Proof of Cochran's Theorem and $R^2$

### 1. Proof of Cochran's Theorem
*   By decomposing $X_1$, the full model can be rearranged to show that the simple regression coefficient $\tilde{\beta}_2$ equals $\hat{\beta}_2 + \hat{\gamma}\hat{\beta}_1$.

### 2. Multiple Correlation Coefficient ($R^2$)
*   **Definition**: $R^2 = \frac{SSR}{SST} = 1 - \frac{SSE}{SST}$
*   **Interpretation**: Proportion of total variation explained by predictors.

### 3. Partial $R^2$
*   **Formula**: $R_{Y, X_1 | X_2}^2 = 1 - \frac{ErrSS(\text{full model})}{ErrSS(\text{reduced model})}$

### 4. Relationship with the F-statistic
*   **Theorem**: $F = \frac{n-p}{p-1} \cdot \frac{R^2}{1 - R^2}$

### 5. Adjusted $R^2$ ($R_{adj}^2$)
*   **Problem**: $R^2$ never decreases when adding more predictors.
*   **Formula**: $R_{adj}^2 = 1 - (1 - R^2) \frac{n-1}{n-p} = 1 - \frac{\hat{\sigma}_{\text{full}}^2}{\hat{\sigma}_{\text{null}}^2}$
