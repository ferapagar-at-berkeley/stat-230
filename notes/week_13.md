# Week 13 Notes: Multinomial Logit & Poisson Regression

## Multinomial Logit Model
* **Identifiability Problem:** A standard multinomial logit model can have too many parameters, making it not fully identified. Infinitely many parameter sets $\beta$ can result in the same probabilities.
* **General Formula:** $\pi_k(x_i) = \frac{\exp(x_i^T \beta_k)}{\sum_{l=1}^K \exp(x_i^T \beta_l)}$.
* **Solution:** Choose a reference category (e.g., category $K$) and set its parameter vector $\beta_K = 0$.
* **Identified Formula:** 
    * For $k < K$: $\pi_k(x_i) = \frac{\exp(x_i^T \beta_k)}{1 + \sum_{l=1}^{K-1} \exp(x_i^T \beta_l)}$
    * For $k = K$: $\pi_K(x_i) = \frac{1}{1 + \sum_{l=1}^{K-1} \exp(x_i^T \beta_l)}$

## Interpretation
* **Log-odds:** $\log\left(\frac{\pi_k(x_i)}{\pi_K(x_i)}\right) = x_i^T \beta_k$. This represents the "relative log-odds" compared to the reference category.
* **Odds Ratio:** $\exp(\beta_{kj})$ is the odds ratio for a one-unit increase in $x_j$ for choosing category $k$ relative to category $K$, holding other variables constant.

## Estimation and Inference
* **Maximum Likelihood Estimation (MLE):** The log-likelihood function $\ell(\beta)$ uses indicator functions $1(y_i = k)$ to sum the log-probabilities of the observed choices.
* **Score Equations:** $\sum_{i=1}^n (1(y_i = k) - \pi_k(x_i)) x_i = 0$.
* **Implementation:** In R, the `nnet` package's `multinom()` function is commonly used.

## Ordinal Outcomes (Proportional Odds Model)
* **Latent Variable Representation:** $Y_i^* = x_i^T \beta + \epsilon_i$ where $\epsilon_i$ follows a logistic distribution.
* **Thresholds:** $Y_i = k$ if $\alpha_{k-1} < Y_i^* \leq \alpha_k$, where $\alpha_1 < \alpha_2 < \dots < \alpha_{K-1}$ are estimated thresholds.
* **Cumulative Probability:** $P(y_i \leq k | x_i) = \frac{\exp(\alpha_k - x_i^T \beta)}{1 + \exp(\alpha_k - x_i^T \beta)}$.
* **Proportional Odds Assumption:** The model assumes the effect of $\beta$ is the same across all threshold levels, meaning the "odds" of being in a lower vs. higher category are shifted proportionally by the covariates.
* **Comparison:** The Proportional Odds model has significantly fewer parameters than the Multinomial Logit model but relies on the assumption that the relationship between covariates and the outcome is consistent across the ordering of categories.

## Regression Models for Counts

### Motivation for Count Models
* **Normal Errors:** Linear models assume normally distributed errors, which is not true for discrete counts.
* **Heteroskedasticity:** Variance in counts usually increases with the mean.
* **Boundedness:** Counts are non-negative ($y \in \{0, 1, 2, \dots\}$), while linear models can predict negative values.
* **Candidate Distributions:** Binomial (for bounded counts), Poisson, and Negative Binomial (for overdispersed data).

### The Poisson Distribution
* **Probability Mass Function (PMF):** $P(Y=k) = \frac{\lambda^k e^{-\lambda}}{k!}, \quad k = 0, 1, 2, \dots$
* **Key Property:** The mean and variance are equal: $E(Y) = Var(Y) = \lambda$
* **Overdispersion:** If the observed variance exceeds the mean ($Var > Mean$), the Poisson assumption is violated, and the **Negative Binomial** distribution should be used instead.

### Poisson Regression Model
* **Linear Predictor:** $\eta_i = x_i^T \beta = \beta_0 + \beta_1 x_{i1} + \dots + \beta_q x_{iq}$
* **Link Function:** $\log(\lambda_i) = x_i^T \beta$
* **Inverse Link (Expected Count):** $\lambda_i = E(y_i|x_i) = e^{x_i^T \beta}$

### Theoretical Foundation: Le Cam's Theorem
* **Definition:** Let $X_1, \dots, X_n$ be independent Bernoulli variables where $X_i \sim Bern(p_i)$.
* **Le Cam's Theorem:** The difference between the distribution of the sum $S_n = \sum X_i$ and a Poisson distribution with $\lambda = \sum p_i$ is bounded:
    $$\sum_{k=0}^\infty |P(S_n=k) - \frac{e^{-\lambda} \lambda^k}{k!}| \le 2 \sum p_i^2$$
* **Implication:** If each $p_i$ is small, the Poisson distribution is an excellent approximation for the total count.

### Interpretation of Coefficients
* **Multiplicative Effect:** A one-unit increase in $x_j$ results in the expected count $\lambda$ being multiplied by $e^{\beta_j}$.
* **Formula:** $\frac{\lambda_{new}}{\lambda_{old}} = e^{\beta_j}$
