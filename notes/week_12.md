# Week 12 Notes

## Lecture 1: WLS, Survey Sampling, and Logistic Regression

### 1. WLS with Aggregated Data
*   **Formula:** $\hat{\beta} = \text{argmin} \sum_{i=1}^n w_i (y_i - x_i^T \beta)^2$.
*   **Weights:** $w_i = n_i$. Variance structure is $\Sigma = \text{diag}(1/n_i)$.

### 2. Survey Sampling & Inverse Probability Weighting (IPW)
*   **Trick:** Weight each sample by the inverse of its selection probability ($w_i = 1/\pi_i$).

### 3. Introduction to Logistic Regression
*   **Logit Link:** $\log\left(\frac{p_i}{1-p_i}\right) = x_i^T \beta$.
*   **Logistic Function:** $p_i = \frac{e^{x_i^T \beta}}{1 + e^{x_i^T \beta}}$.
*   **Interpretation:** $e^{\beta_j}$ represents the Odds Ratio.

---

## Lecture 2: Modeling Binary Outcomes

### 1. Latent Variable Interpretation
*   **Mechanism:** $Y_i = 1\{x_i^T \beta - u_i > 0\}$.
*   **Probability:** $P(y_i = 1 | x_i) = F_u(x_i^T \beta)$.

### 2. Fitting the Model and Inference
*   **Log-Likelihood:** $\ell(\beta) = \sum_{i=1}^n [y_i \log(\pi_i) + (1-y_i) \log(1 - \pi_i)]$.
*   **Inference:** $\hat{\beta}_{MLE} \approx N(\beta, I(\beta)^{-1})$, where Fisher Information $I(\beta) = X^T W X$.

---

## Lecture 3: Iterative Estimation and Multinomial Logistic Regression

### 1. Iterative Estimation (IRLS)
*   **Update Rule:** $\hat{\beta}_{new} = \hat{\beta}_{old} + (X^T \hat{W}_{old} X)^{-1} X^T (Y - \hat{\vec{\pi}}_{old})$.
*   **Hessian:** $-X^T W X$, where $W_{ii} = \pi_i(1-\pi_i)$.

### 2. Properties of MLE
*   **Zero Residuals:** $\sum x_i (y_i - \hat{\pi}_i) = 0$.

### 3. Regularization
*   **Ridge:** $\arg \min_{\beta} -\frac{1}{n} \sum \ell_i(\beta) + \lambda \sum \beta_j^2$.
*   **LASSO:** Uses $L_1$ penalty instead of $L_2$.

### 4. Multinomial Logistic Regression
*   **Model:** $P(y_i = k | x_i) = \pi_{ki} = \frac{\exp(x_i^T \beta_k)}{\sum_{j=1}^K \exp(x_i^T \beta_j)}$.
