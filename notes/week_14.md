# Week 14 Notes: Advanced GLMs and Clustered Data

## 1. GLMs and Poisson/Negative Binomial Regression

### Recap of GLMs
*   **Motivation**: Standard linear models ($Y_i = x_i^T \beta + \epsilon_i$) are unsuitable when the response variable $Y_i$ is restricted to a specific range (e.g., binary outcomes or non-negative counts).
*   **General Structure**: $Y_i$ follows a distribution with parameter $\theta_i = g^{-1}(x_i^T \beta)$, where $g$ is the link function.
*   **Logistic Regression**: Used for binary outcomes where $Y_i \sim \text{Bern}(\pi_i)$ and $\pi_i = \frac{\exp(x_i^T \beta)}{1 + \exp(x_i^T \beta)}$.
*   **Multinomial Logistic Regression**: Extends logistic regression to $K$ categories.

### Poisson Regression
*   **Model**: $Y_i \sim \text{Poisson}(\lambda_i)$, with the link function $\lambda_i = \exp(x_i^T \beta)$.
*   **Estimation**: Parameters $\beta$ are estimated using Maximum Likelihood. The score function is $\sum_{i=1}^n x_i(y_i - e^{x_i^T \beta}) = 0$.
*   **Newton's Method**: An iterative algorithm is used for estimation: $\hat{\beta}^{\text{new}} = \hat{\beta}^{\text{old}} - (X^T W^{\text{old}} X)^{-1} X^T (Y - \Lambda^{\text{old}})$, where $W$ is a weight matrix $\text{diag}(\lambda_i)$.
*   **Inference**: Asymptotically, $\hat{\beta} \sim N(\beta, (X^T \hat{W} X)^{-1})$, allowing for the construction of confidence intervals and hypothesis tests.

### Negative Binomial Regression
*   **Problem (Overdispersion)**: Poisson regression assumes equidispersion ($E(Y) = Var(Y)$). In practice, count data often exhibits overdispersion ($Var(Y) > E(Y)$).
*   **Model**: $Y_i \sim NB(\mu_i, \theta)$, where $\mu_i = \exp(x_i^T \beta)$.
*   **Properties**: 
    *   $E(Y_i) = \mu_i$
    *   $Var(Y_i) = \mu_i + \frac{\mu_i^2}{\theta}$
    *   As $\theta \to \infty$, the distribution converges to Poisson.
*   **Derivation**: Derived as a Poisson-Gamma mixture where $Y|\lambda \sim \text{Poisson}(\lambda)$ and $\lambda \sim \text{Gamma}(\theta, \theta/\mu)$.
*   **Fisher Information**: A key result is that the Fisher Information matrix $I(\beta, \theta)$ is block diagonal because the expected cross-partial derivative $E\left[\frac{\partial^2 \log L}{\partial \beta \partial \theta}\right] = 0$.
*   **Implications**: This independence between $\hat{\beta}$ and $\hat{\theta}$ simplifies numerical estimation and ensures that inference for the regression coefficients $\beta$ is robust to the estimation of the dispersion parameter $\theta$.

## 2. Zero-Inflated Models for Count Data
These models are used when standard Poisson or Negative Binomial (NB) distributions fail to account for an "excess" of zeros in the data.

### Zero-Inflated Poisson (ZIP) Model
The response variable $Y_i$ is modeled as a mixture:
$$Y_i \sim \begin{cases} 0 & \text{with probability } p_i \\ \text{Poisson}(\lambda_i) & \text{with probability } 1-p_i \end{cases}$$
Where the Poisson mean is $\lambda_i = \exp(x_i^T \beta)$.

### Zero-Inflated Negative Binomial (ZINB) Model
Similar to ZIP, but using a Negative Binomial distribution for the non-zero state to handle overdispersion:
$$Y_i \sim \begin{cases} 0 & \text{with probability } p_i \\ NB(\mu_i, \theta) & \text{with probability } 1-p_i \end{cases}$$
Where $\mu_i = \exp(x_i^T \beta)$.

### Link Function for the Zero State ($p_i$)
A logistic regression (logit link) is typically used to model the probability of being in the "always zero" state:
$$p_i = \frac{\exp(x_i^T \gamma)}{1 + \exp(x_i^T \gamma)}$$
*   $\gamma$: Describes the tendency of $Y_i$ to be zero.
*   $\beta$: Describes the behavior of the counts when they are not automatically zero.

### Implementation in R
The `pscl` package provides the `zeroinfl()` function:
`zeroinfl(y ~ x, dist = "poisson")` or `dist = "negbin"`.

## 3. Correlated and Clustered Data

### Clustered Data Structure
*   $m$ independent clusters, each with $n_i$ observations. Total observations $n = \sum_{i=1}^m n_i$.
*   **Independence Assumption**: $Y_{is} \perp Y_{jt} \mid x$ if the cluster indices $s \neq t$.
*   **Dependence Assumption**: Observations within the same cluster ($Y_{is}$ and $Y_{js}$) are generally dependent.

### Linear Model for Clustered Data
$$y_{it} = x_{it}^T \beta + \epsilon_{it}$$
Where $E(\epsilon_{it} \mid x_{it}) = 0$.
*   **Key Finding**: Even with dependence, the OLS estimator $\hat{\beta}_{OLS} = (x^T x)^{-1} x^T y$ remains **unbiased** for $\beta$, provided the conditional mean is correctly specified.

### Covariance Structure
The covariance matrix of the errors $Cov(\vec{\epsilon} \mid x)$ is **block diagonal**:
$$Cov(\vec{\epsilon} \mid x) = \begin{pmatrix} \Sigma_1 & 0 & \dots & 0 \\ 0 & \Sigma_2 & \dots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & \dots & \Sigma_m \end{pmatrix}$$
Where each $\Sigma_j \in \mathbb{R}^{n_j \times n_j}$ is an unknown positive definite matrix representing within-cluster covariance.

## 4. Inference for Clustered Data

### Recap: Inference for HLM and OLS
*   **Problem**: Standard OLS assumes i.i.d. errors. In clustered data, this assumption fails.
*   **Consistency**: $\hat{\beta} \xrightarrow{p} \beta$ as long as the predictors are not correlated with the error term, but standard errors will be incorrect if clustering is ignored.
*   **Strategy**: Use the "Sandwich" estimator (Huber-White) to provide robust standard errors.

### Inference for Clustered OLS
*   **Notation**: Let $X^{(i)} \in \mathbb{R}^{n_i \times p}$ and $Y^{(i)} \in \mathbb{R}^{n_i}$ represent the data for cluster $i$, where $m$ is the number of clusters.
*   **Asymptotic Normality**: As $m \to \infty$, the estimator $\hat{\beta}$ follows:
    $$\hat{\beta} \xrightarrow{d} N\left(\beta, \left(\sum_{i=1}^m X^{(i)T} X^{(i)}\right)^{-1} \left(\sum_{i=1}^m X^{(i)T} \epsilon^{(i)} \epsilon^{(i)T} X^{(i)}\right) \left(\sum_{i=1}^m X^{(i)T} X^{(i)}\right)^{-1}\right)$$
*   **Clustered Standard Errors**: The middle term ("meat" of the sandwich) is estimated using the residuals from each cluster: $\sum_{i=1}^m X^{(i)T} \hat{\epsilon}^{(i)} \hat{\epsilon}^{(i)T} X^{(i)}$.

### GEE (Generalized Estimating Equations)
*   **Purpose**: Extends the clustered inference framework to Generalized Linear Models (GLMs).
*   **General Score Equation**:
    $$\sum_{i=1}^m \frac{\partial \mu(X^{(i)}, \beta)}{\partial \beta} V^{-1}(X^{(i)}, \beta) [Y^{(i)} - \mu(X^{(i)}, \beta)] = 0$$
*   **Working Covariance Matrix ($V$)**:
    *   This represents the assumed correlation structure within clusters.
    *   **Key Property**: Asymptotic normality holds even if the "Working Covariance" is misspecified.
    *   Typically, an "independence" working covariance is used, treating observations as independent for the point estimate but correcting standard errors using the sandwich form.
*   **Variance Form**: $\frac{1}{m} B^{-1} M B^{-1}$
    *   $M = \frac{1}{m} \sum_{i=1}^m U_i(\beta) U_i(\beta)^T$ (Outer product of cluster scores)
    *   $B = \frac{1}{m} \sum_{i=1}^m \frac{\partial U_i(\beta)}{\partial \beta}$ (Derivative of the scores)

### Summary Hierarchy of Robust Inference
1.  **OLS** $\to$ Robust Standard Errors (Sandwich)
2.  **OLS + Clusters** $\to$ Clustered Standard Errors
3.  **GLM + Clusters** $\to$ GEE (Generalized Estimating Equations)

### Implementation
*   In **R**, GEE can be implemented using the `gee` package.
*   Use `corstr = "independence"` to specify the working covariance as the standard GLM variance while still obtaining cluster-robust standard errors.
