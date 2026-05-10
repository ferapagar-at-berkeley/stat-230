# Week 9 Notes

## Lecture 1: Overfitting and Model Selection

### 1. The Problem of Overfitting: Freedman (1983)
*   **Concept**: High-dimensional models with irrelevant covariates can produce misleadingly high $R^2$.
*   **Formula**: $E(R^2) = \frac{p-1}{n-1}$.

### 2. Variance Inflation Factor (VIF)
*   **Coefficient Variance**: $\text{Var}(\hat{\beta}_j) = \frac{\sigma^2}{\sum_{i=1}^n (x_{ij} - \bar{x}_j)^2} \times \text{VIF}_j$.
*   **VIF Formula**: $\text{VIF}_j = \frac{1}{1 - R_j^2}$.

### 3. Model Selection Criteria
*   **Adjusted $R^2$ ($\bar{R}^2$)**: $\bar{R}^2 = 1 - \frac{n-1}{n-p}(1 - R^2)$.
*   **AIC**: $AIC = n \log\left(\frac{RSS}{n}\right) + 2p$.
*   **BIC**: $BIC = n \log\left(\frac{RSS}{n}\right) + p \log(n)$.
*   **PRESS**: $\text{PRESS} = \sum_{i=1}^n \frac{\hat{\epsilon}_i^2}{(1 - h_{ii})^2}$.

---

## Lecture 2: Model Selection and Ridge Regression

### 1. Greedy Search Algorithms
*   **Forward Search**: Add best variable.
*   **Backward Search**: Delete worst variable.
*   **Stepwise Search**: Hybrid approach.

### 2. Ridge Regression
*   **Numerical Stability**: Adds $\lambda I_p$ to $X^T X$.
*   **Penalized Loss**: $RSS_{Ridge}(b) = \sum_{i=1}^n (y_i - \sum_{j=1}^p b_j x_{ji})^2 + \lambda \sum_{j=1}^p b_j^2$.
*   **Estimator**: $\hat{\beta}_{Ridge} = (X^T X + \lambda I_p)^{-1} X^T Y$.

### 3. Practical Implementation
*   **Intercept**: Center data, intercept becomes 0.
*   **Variable Scaling**: Standardize $X$ (mean 0, variance 1).

---

## Lecture 3: SVD and Ridge Regression

### 1. SVD Representation
*   **SVD of X**: $X = UDV^T$.
*   **Estimator via SVD**: $\hat{\beta}_{ridge}^{(\lambda)} = V \text{diag}\left(\frac{d_j}{d_j^2 + \lambda}\right) U^T Y$.

### 2. Statistical Properties
*   **Expectation (Bias)**: $E[\hat{\beta}_{ridge}^{(\lambda)}] = V \text{diag}\left(\frac{d_j^2}{d_j^2 + \lambda}\right) V^T \beta$.
*   **Covariance**: $\text{Cov}(\hat{\beta}_{ridge}^{(\lambda)}) = \sigma^2 V \text{diag}\left(\frac{d_j^2}{(d_j^2 + \lambda)^2}\right) V^T$.
*   **Key Property**: $\text{Cov}(\hat{\beta}_{ridge}^{(\lambda)}) \preceq \text{Cov}(\hat{\beta}_{OLS})$.

### 3. MSE Theorem
*   $MSE(\lambda) = \sum_{j=1}^p \frac{\lambda^2 \gamma_j^2}{(d_j^2 + \lambda)^2} + \sum_{j=1}^p \frac{\sigma^2 d_j^2}{(d_j^2 + \lambda)^2}$ (Bias + Variance).

### 4. Selecting $\lambda$
*   **Cross-Validation**: Minimize prediction error using a grid of $\lambda$.
*   **Hat Matrix**: $H(\lambda) = X(X^T X + \lambda I)^{-1} X^T$.
