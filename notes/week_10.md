# Week 10 Notes

## Lecture 1: PCA, PCR, and LASSO Fundamentals

### 1. Principal Component Analysis (PCA) Fundamentals
*   **Sample Covariance**: $\widehat{Cov}(x_i^T v) \propto v^T (X^T X) v = Q(v)$.
*   **Solution**: Optimal direction $v_1$ is the eigenvector associated with the largest eigenvalue of $X^T X$.

### 2. PCA and SVD Connection
*   **Decomposition**: $X^T X = V D^2 V^T$.
*   **Approximation**: Use first $k$ eigenvectors $X(v_1 \dots v_k)$.

### 3. Principal Component Regression (PCR)
*   **Method**: Replace original predictors $X$ with their first $p^*$ principal components.

### 4. LASSO
*   **Objective**: $\min_{b \in \mathbb{R}^p} \left[ RSS(b) + \lambda \sum_{j=1}^p |b_j| \right]$.
*   **Geometric Comparison**: Ridge constraint region is a circle; LASSO constraint region is a diamond (L1 norm). The RSS ellipse hits a corner first, creating a sparse model.

---

## Lecture 2: Fitting LASSO and Elastic Net

### 1. The LASSO Optimization Problem
*   $L_1$ penalty is non-differentiable at zero. We use **Coordinate Descent**.

### 2. Soft-thresholding Lemma
*   **Function**:
    $$S(b_0, \lambda) = \begin{cases} b_0 - \lambda & \text{if } b_0 \ge \lambda \\ 0 & \text{if } b_0 \in (-\lambda, \lambda) \\ b_0 + \lambda & \text{if } b_0 \le -\lambda \end{cases}$$

### 3. Coordinate Descent Algorithm
*   Iteratively update each coefficient using the soft-thresholding result on partial residuals.

### 4. Elastic Net
*   **Objective Function**: $RSS + \lambda \sum_{j=1}^p \left( \alpha b_j^2 + (1-\alpha) |b_j| \right)$.
*   Maintains sparsity like LASSO but keeps correlated covariates together.

---

## Lecture 3: Transformations in Linear Models

### 1. Logarithmic Transformations
*   **Log-Level Model**: $\log(Y) = \beta_0 + \beta_1 x + \epsilon$.
    *   **Interpretation**: A unit increase in $x$ is associated with a multiplicative factor of $\exp(\beta_1)$ in $Y$.
    *   **Percentage Change**: Approximately $\beta_1 \times 100\%$.
*   **Log-Log Model**: $\log(Y) = \beta_0 + \beta_1 \log(x) + \epsilon$.
    *   **Elasticity**: A 1% increase in $x$ is associated with a $\beta_1\%$ increase in $Y$.

### 2. Box-Cox Transformation
*   **Formula**:
    $$Y^{(\lambda)} = \begin{cases} \frac{Y^\lambda - 1}{\lambda} & \text{if } \lambda \neq 0 \\ \log Y & \text{if } \lambda = 0 \end{cases}$$
*   **Common $\lambda$ Values**: $1$ (none), $0$ ($\log$), $0.5$ ($\sqrt{Y}$), $-1$ ($1/Y$).
