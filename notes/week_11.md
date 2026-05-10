# Week 11 Notes

## Lecture 1: Transformations and Interactions

### 1. Detecting the Need for Transformation
*   **Non-linear patterns:** Suggests transforming $X$ or adding polynomials.
*   **Fan-shape patterns:** Heteroscedasticity suggests transforming $Y$.

### 2. Transforming X: Polynomial Regression and GAM
*   **Model:** $Y_i = \beta_0 + \beta_1 x_i + \dots + \beta_p x_i^p + \epsilon_i$.
*   **GAM:** $Y = \beta_0 + f_1(x_1) + \dots + f_k(x_k) + \epsilon$.

### 3. Transforming Y: Stabilizing Variance
*   **Box-Cox Transformation:** $Y^{(\lambda)} = \frac{Y^\lambda - 1}{\lambda}$ if $\lambda \neq 0$, and $\log(Y)$ if $\lambda = 0$.

### 4. Interactions
*   **Model:** $Y_i = \beta_0 + \beta_1 x_{i1} + \beta_2 x_{i2} + \beta_{12} (x_{i1} \cdot x_{i2}) + \epsilon_i$.
*   **Hierarchical Principle:** Include main effects if interaction is included.

---

## Lecture 2: Interactions in Linear Models and Non-linear Models

### 1. Interactions in Linear Models
*   **Heterogeneous Treatment Effects:** $\text{Effect} = \hat{\beta}_z + \hat{\beta}_{xz} x_i$.
*   **Average Partial Effect (APE):** $APE = \hat{\beta}_z + \hat{\beta}_{xz} \bar{X}$.
*   **Centering:** Centering $x$ makes $\hat{\beta}_z$ equal to the APE.

### 2. Practical Considerations for Interactions
*   **Statistical Power:** It is harder to detect interactions. Variance of interaction is much larger.

### 3. Introduction to Non-linear Models
*   **LPM Problems:** Heteroscedasticity and predictions outside $[0, 1]$.
*   **Link Functions:** $P(Y_i=1 | x_i) = G(x_i' \beta)$.
    *   **Probit:** Standard normal CDF.
    *   **Logit:** Logistic CDF.

---

## Lecture 3: Weighted Least Squares (WLS)

### 1. Generalized Gauss-Markov Model (GLS)
*   **Model:** $Y = X\beta + \epsilon$, with $\epsilon \sim [\vec{0}, \sigma^2 \Sigma]$.
*   **WLS Special Case:** $\Sigma = \text{diag}(1/w_1, \dots, 1/w_n)$. Higher weights mean lower variance.

### 2. The Transformation Trick
*   **Transformation:** Multiply observation by $\sqrt{w_i}$ so the transformed model satisfies standard i.i.d. error assumptions.

### 3. Estimators
*   **WLS Estimator:** $\hat{\beta}_{WLS} = (X^T W X)^{-1} X^T W Y$.
*   **Objective Function:** Minimizes $\sum_{i=1}^n w_i (y_i - x_i^T \beta)^2$.

### 4. Inference
*   **Robust Inference:** Sandwich Estimator $\hat{V}_{WLS} = \frac{1}{n} (B_n^{WLS})^{-1} (\hat{M}_n^{WLS}) (B_n^{WLS})^{-1}$.
