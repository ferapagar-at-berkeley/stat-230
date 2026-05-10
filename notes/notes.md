# Week 1 Notes

## Lecture 1: Introduction to Data Structure and Linear Regression

### 1. Data Structure and Notation
The fundamental components of a statistical dataset:
*   **Response Vector ($Y$):** $Y \in \mathbb{R}^n$. The outcome or dependent variable.
*   **Covariates Matrix ($X$):** $X \in \mathbb{R}^{n \times p}$, where $n$ is observations and $p$ is features. Also called predictors.
*   **Index ($i$):** Represents individual observations from $1$ to $n$.

### 2. The Linear Regression Model
Linear regression approximates the relationship between $X$ and $Y$:
*   **Matrix Form:** $Y \approx X\beta$, where $\beta \in \mathbb{R}^p$ are the coefficients.
*   **Individual Observation Form:** $Y_i \approx \beta_1 x_{i1} + \beta_2 x_{i2} + \dots + \beta_p x_{ip}$ for all $i$.
*   **Simple Regression:** $Y_i \approx \alpha + \beta x_i$. In matrix notation, this includes an intercept term by adding a column of ones to $X$.

### 3. Purposes of Regression
1.  **Description/Explanation:** To understand the relationship between variables.
2.  **Prediction/Measurement:** To predict a difficult-to-measure outcome.
3.  **Causal Inference:** To measure the impact of intervening or changing $X_i$ on $Y$.

### 4. Rationale for Linear Regression
*   Computationally efficient and conceptually simple.
*   Basis for advanced statistical and machine learning methods.
*   Direct link between statistical models and linear algebra.

### 5. Historical Example: Francis Galton
*   Child height ($Y$) vs. weighted average of parent height ($X$).
*   $Y_i \approx \alpha + \beta X_i$.
*   Demonstrates linear relationship and "regression toward the mean".

---

## Lecture 2: Linear Algebra Review

### 1. Vectors and Matrices
*   **Vectors:** $\vec{v} \in \mathbb{R}^n$ are treated as column vectors.
*   **Matrices:** $A \in \mathbb{R}^{n \times m}$ with elements $A_{ij}$. Can be viewed as a collection of row vectors or column vectors.

### 2. Column Space ($C(A)$)
*   Set of all linear combinations of the columns of $A$: $C(A) = \{ \sum_{j=1}^m \alpha_j \vec{A}_j : \alpha_j \in \mathbb{R} \}$.
*   $\vec{v} \in C(A)$ iff there exists $\vec{b}$ such that $A\vec{b} = \vec{v}$.

### 3. Orthogonality and Orthonormality
*   **Orthogonal Vectors:** $\vec{v}_1 \perp \vec{v}_2 \iff \vec{v}_1^T \vec{v}_2 = 0$.
*   **Orthonormal Set:** $\{\vec{v}_i\}$ is orthonormal if $\vec{v}_i^T \vec{v}_j = \delta_{ij}$.
*   **Orthogonal Matrix:** Square matrix $A$ is orthogonal if $A^T A = I$.

### 4. Rank
*   $\text{rank}(A)$ is the maximum number of orthonormal vectors from $C(A)$.

### 5. Eigendecomposition (Spectral Theorem)
*   For symmetric $A = A^T$, $A = P \Lambda P^T$, where $P$ is orthogonal (eigenvectors) and $\Lambda$ is diagonal (eigenvalues).
*   **Properties:**
    *   $A^k = P \Lambda^k P^T$
    *   $A^{-1} = P \Lambda^{-1} P^T$ (if all $\lambda_i \neq 0$)
    *   $A^{1/2} = P \Lambda^{1/2} P^T$ (if all $\lambda_i \geq 0$)
    *   $\text{rank}(A) = \text{number of non-zero eigenvalues}$.
    *   $\det(A) = \prod_{i=1}^n \lambda_i$.

### 6. Quadratic Forms
*   $\vec{x}^T A \vec{x} = \sum_{i,j} a_{ij} x_i x_j$. Matrices are generally assumed symmetric.

### 7. Positive Semidefinite (PSD) and Positive Definite (PD)
*   **PSD ($A \succeq 0$):** $\vec{x}^T A \vec{x} \geq 0 \iff$ all eigenvalues $\lambda_i \geq 0$.
*   **PD ($A \succ 0$):** $\vec{x}^T A \vec{x} > 0$ for $\vec{x} \neq 0 \iff$ all eigenvalues $\lambda_i > 0$.

### 8. Trace
*   $\text{Trace}(A) = \sum_{i=1}^n a_{ii}$.
*   **Properties:**
    *   Linearity: $\text{Tr}(A+B) = \text{Tr}(A) + \text{Tr}(B)$.
    *   Cyclic: $\text{Tr}(AB) = \text{Tr}(BA)$.
    *   Spectral: $\text{Tr}(A) = \sum_{i=1}^n \lambda_i$.
# Week 2 Notes

## Lecture 1: Advanced Linear Algebra, Calculus, and Probability

### 1. Linear Algebra: Projection Matrices
*   **Definition**: A matrix $H \in \mathbb{R}^{n \times n}$ is a **projection matrix** if and only if:
    1.  **Symmetry**: $H^T = H$
    2.  **Idempotency**: $H^2 = H$
*   **Key Theorem**: If $H$ is a projection matrix, then all its eigenvalues $\lambda$ are either $0$ or $1$.
*   **Properties**:
    *   **Trace and Rank**: $tr(H) = \sum \lambda_i = rank(H)$. The trace of a projection matrix equals its rank (the number of non-zero eigenvalues).
    *   **Geometric Interpretation**: $H$ projects vectors into its column space $C(H)$.

### 2. Vector Calculus
*   **Scalar-valued functions ($f: \mathbb{R}^n \to \mathbb{R}$)**:
    *   **Gradient**: $\nabla_{\vec{x}} f(\vec{x}) = \frac{\partial f(\vec{x})}{\partial \vec{x}} = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix} \in \mathbb{R}^n$.
    *   **Linear Function**: If $f(\vec{x}) = \vec{a}^T \vec{x}$, then $\frac{\partial f}{\partial \vec{x}} = \vec{a}$.
    *   **Quadratic Form**: If $f(\vec{x}) = \vec{x}^T A \vec{x}$ and $A$ is symmetric, then $\frac{\partial f}{\partial \vec{x}} = 2 A \vec{x}$.
*   **Vector-valued functions ($f: \mathbb{R}^n \to \mathbb{R}^d$)**:
    *   **Jacobian**: $\frac{\partial f}{\partial \vec{x}} \in \mathbb{R}^{d \times n}$, where the $(i,j)$ element is $\frac{\partial f_i}{\partial x_j}$.
    *   **Linear Transformation**: If $f(\vec{x}) = B \vec{x}$ (where $B \in \mathbb{R}^{d \times n}$), then $\frac{\partial f}{\partial \vec{x}} = B$.

### 3. Vector Probability
*   **Random Vector**: $\vec{V} = (V_1, \dots, V_p)^T$.
*   **Expectation**: $E[\vec{V}] = (E[V_1], \dots, E[V_p])^T \in \mathbb{R}^p$.
*   **Covariance Matrix**: $Cov(\vec{V}) = \Sigma \in \mathbb{R}^{p \times p}$, where $\Sigma_{ij} = Cov(V_i, V_j)$.
    *   Formula: $Cov(\vec{V}) = E[(\vec{V} - E[\vec{V}])(\vec{V} - E[\vec{V}])^T]$.
*   **Cross-Covariance**: $Cov(\vec{U}, \vec{V}) = E[(\vec{U} - E[\vec{U}])(\vec{V} - E[\vec{V}])^T] \in \mathbb{R}^{p \times q}$.
*   **Linear Transformation Properties**:
    *   $E[A\vec{V} + \vec{c}] = A E[\vec{V}] + \vec{c}$
    *   $Cov(A\vec{V} + \vec{c}) = A Cov(\vec{V}) A^T$
    *   $Cov(A\vec{V} + \vec{c}, B\vec{U} + \vec{d}) = A Cov(\vec{V}, \vec{U}) B^T$

### 4. Multivariate Normal (MVN) Distribution
*   **Standard MVN**: A random vector $\vec{Z} = (Z_1, \dots, Z_n)^T$ is standard multivariate normal if $Z_i \overset{iid}{\sim} N(0, 1)$.
*   **Notation**: $\vec{Z} \sim N_n(\vec{0}, I_n)$, where $\vec{0}$ is the mean vector and $I_n$ is the identity covariance matrix.
*   **Univariate Normal PDF Reference**: $f_z(z) = \frac{1}{\sqrt{2\pi}} \exp(-\frac{1}{2} z^2)$.

---

## Lecture 2: General MVN, Quadratic Forms, and Intro to Regression

### 1. General Multivariate Normal (MVN) Distribution
*   **Definition:** A random variable $Y \in \mathbb{R}^p$ is MVN, denoted $Y \sim N_p(\mu, \Sigma)$, if it can be expressed as $Y = \mu + AZ$, where:
    *   $\mu \in \mathbb{R}^p$ is the mean vector.
    *   $\Sigma \in \mathbb{R}^{p \times p}$ is a symmetric and positive semi-definite covariance matrix.
    *   $Z \sim N_n(0, I_n)$ is a standard normal random vector.
    *   $A$ is a matrix such that $AA^T = \Sigma$.
*   **Key Properties:**
    *   **Linear Transformations:** If $Y \sim N_n(\mu, \Sigma)$, then $BY + c \sim N_p(B\mu + c, B\Sigma B^T)$.
    *   **Independence:** For a partitioned MVN vector, sub-vectors are independent if and only if their covariance is zero ($\Sigma_{12} = 0 \iff Y_1 \perp Y_2$).

### 2. Quadratic Forms of Random Vectors
*   **Expectation Theorem:** For any random vector $Y$ with mean $\mu$ and covariance $\Sigma$:
    $$E[Y^T A Y] = \text{tr}(A\Sigma) + \mu^T A \mu$$

### 3. Chi-squared ($\chi^2$) Distribution and Quadratic Forms
*   **Standardized MVN:** If $Y \sim N_n(\mu, \Sigma)$ and $\Sigma$ is invertible:
    $$(Y-\mu)^T \Sigma^{-1} (Y-\mu) \sim \chi^2_n$$
*   **Projection Matrices:** If $Y \sim N_n(0, I_n)$ and $H$ is a projection matrix with rank $k$, then $Y^T H Y \sim \chi^2_k$.
*   **Theorem 3:** If $Y \sim N_n(0, H)$ where $H$ is a projection matrix of rank $k$, then $Y^T Y \sim \chi^2_k$.

### 4. Introduction to Simple Linear Regression
*   **Motivation:** Modeling the relationship between variables.
*   **Least Squares Criterion:** Find estimates $(\hat{\alpha}, \hat{\beta})$ that minimize the sum of squared residuals:
    $$(\hat{\alpha}, \hat{\beta}) = \text{argmin}_{a, b} \sum_{i=1}^n (Y_i - a - b x_i)^2$$

---

## Lecture 3: Least Squares Regression Derivation and Geometry

### 1. Simple Linear Regression
*   **Objective**: Minimize the sum of squared residuals:
    $$(\hat{\alpha}, \hat{\beta}) = \text{argmin}_{a,b} \sum_{i=1}^n (Y_i - a - bX_i)^2$$
*   **Normal Equations**:
    1.  $\bar{y} - a - b\bar{x} = 0$
    2.  $\overline{xy} - a\bar{x} - b\overline{x^2} = 0$
*   **Solutions**:
    *   **Slope ($\hat{\beta}$)**: $\frac{\widehat{cov}(X,Y)}{\widehat{var}(X)} = \frac{\overline{xy} - \bar{x}\bar{y}}{\overline{x^2} - (\bar{x})^2}$
    *   **Intercept ($\hat{\alpha}$)**: $\bar{y} - \hat{\beta}\bar{x}$
*   **Key Insight**: The best-fit line always passes through the point of means $(\bar{x}, \bar{y})$.
*   **Standardization**: If $X$ and $Y$ are standardized, the intercept is 0 and the slope $\hat{\beta}$ equals the sample correlation coefficient.

### 2. Multiple Regression (Matrix Notation)
*   **Objective**: Minimize the squared norm of the residual vector: $||y - Xb||^2$.
*   **Design Matrix ($X$)**: $n \times p$ matrix of predictors.
*   **Normal Equations**: $X^T X \hat{\beta} = X^T Y$.
*   **Closed-form Solution**: $\hat{\beta} = (X^T X)^{-1} X^T Y$.

### 3. Geometric Intuition
*   **Concept**: Treat each variable (column of $X$) as a vector in $\mathbb{R}^n$.
*   **Projection**: The predicted values $X\hat{\beta}$ represent the **orthogonal projection** of the response vector $\vec{Y}$ onto the subspace $C(X)$ (the column space of $X$).
*   **Orthogonality Condition**: The residual vector $(\vec{Y} - X\hat{\beta})$ is perpendicular to every column $\vec{X}_j$ of $X$.
*   **Verification**: $X^T(Y - X\hat{\beta}) = 0 \implies X^T X \hat{\beta} = X^T Y$.
# Week 3 Notes

## Lecture 1: Geometric and Statistical Properties of OLS

### 1. Geometric Interpretation of OLS
*   **The Model:** $\vec{Y} = X\hat{\beta} + \hat{\varepsilon}$
*   **The Concept:** The fitted values $X\hat{\beta}$ represent the orthogonal projection of the response vector $\vec{Y}$ into the column space of $X$, denoted $C(X)$.
*   **The Hat Matrix ($H$):** 
    *   $\hat{Y} = HY = X(X^T X)^{-1} X^T \vec{Y}$
    *   $H = X(X^T X)^{-1} X^T$ (the "hat" matrix because it puts the hat on $Y$).
    *   $H$ is symmetric ($H = H^T$) and idempotent ($H^2 = H$).
*   **Residuals:** $\hat{\varepsilon} = (I-H)Y$. These are orthogonal to the column space of $X$.

### 2. Key Remarks and Special Cases
*   **Decomposition:** $\vec{Y} = \hat{Y} + \hat{\varepsilon}$ (the vector $\vec{Y}$ is the sum of its projection and the residual).
*   **Intercept Term:** If the matrix $X$ contains a column of 1s (an intercept), then the sum of residuals is always zero ($\sum \hat{\varepsilon}_i = 0$).
*   **Simplest Case:** If $X$ is just a column of 1s, the OLS estimator $\hat{\beta}$ is simply the sample mean $\bar{y}$.
*   **Non-Full Rank $X$:** If $X^T X$ is not invertible (not full rank), there are infinitely many choices for $\hat{\beta}$, but the fitted values $\hat{Y}$ remain unique.

### 3. The Gauss-Markov Probability Model
To understand the statistical properties, the lecture assumes:
*   $E[\vec{\varepsilon} | X] = 0$
*   $Cov(\vec{\varepsilon} | X) = \sigma^2 I_n$ (Homoscedasticity and no correlation between errors).
*   This implies $E[\vec{Y} | X] = X\beta$ and $Cov(\vec{Y} | X) = \sigma^2 I_n$.

### 4. Properties of Estimators (Expected Values and Covariances)
*   **Parameter Estimator ($\hat{\beta}$):**
    *   $E(\hat{\beta} | X) = \beta$ (Unbiased).
    *   $Cov(\hat{\beta} | X) = \sigma^2 (X^T X)^{-1}$.
*   **Fitted Values ($\hat{Y}$):**
    *   $E(\hat{Y} | X) = X\beta$.
    *   $Cov(\hat{Y} | X) = \sigma^2 H$.
*   **Residuals ($\hat{\varepsilon}$):**
    *   $E(\hat{\varepsilon} | X) = 0$.
    *   $Cov(\hat{\varepsilon} | X) = \sigma^2 (I-H)$.
*   **Correlation:** A key result is that $\hat{Y}$ and $\hat{\varepsilon}$ are **uncorrelated**.

### 5. Estimating the Error Variance ($\sigma^2$)
*   The sum of squared residuals (SSR) is $\hat{\varepsilon}^T \hat{\varepsilon} = Y^T (I-H) Y$.
*   By taking the expectation of the quadratic form: $E(\hat{\varepsilon}^T \hat{\varepsilon}) = \sigma^2 Tr(I-H) = \sigma^2 (n - p)$, where $n$ is the number of observations and $p$ is the rank of $X$.
*   **Unbiased Estimator for $\sigma^2$:**
    $$\hat{\sigma}^2 = \frac{\sum \hat{\varepsilon}_i^2}{n-p}$$

---

## Lecture 2: Gauss-Markov Theorem and Normal Linear Model

### 1. The Gauss-Markov Theorem
*   **Theorem**: Under the Gauss-Markov model ($E[\epsilon]=0, cov(\epsilon)=\sigma^2 I$), $\hat{\beta}$ is the **Best Linear Unbiased Estimator (BLUE)**.
*   **Criteria for BLUE**:
    1.  **Linear**: $\tilde{\beta} = AY$.
    2.  **Unbiased**: $E[\tilde{\beta}] = \beta \implies AX = I$.
    3.  **Best**: Smallest variance. $cov(\tilde{\beta}) - cov(\hat{\beta})$ is p.s.d.
*   **Proof Logic**:
    *   $cov(\hat{\beta}, \tilde{\beta} - \hat{\beta}) = 0$
    *   $cov(\tilde{\beta}) = cov(\hat{\beta}) + cov(\tilde{\beta} - \hat{\beta}) \ge cov(\hat{\beta})$.

### 2. Normal Linear Model (NLM)
*   **Assumption**: $\vec{Y} \sim N_n(X\beta, \sigma^2 I_n)$.
*   **Key Results**:
    1.  **Estimator Distribution**: $\hat{\beta} \sim N_p(\beta, \sigma^2 (X^T X)^{-1})$.
    2.  **Residual Distribution**: $\hat{\epsilon} \sim N_n(0, \sigma^2 (I - H))$.
    3.  **Variance Estimator**: $\frac{(n-p)\hat{\sigma}^2}{\sigma^2} \sim \chi^2_{n-p}$.
    4.  **Independence**: $\hat{\beta}$ and $\hat{\sigma}^2$ are independent.

### 3. Key Mathematical Formulas
*   **Condition for Unbiasedness**: $AX = I$
*   **OLS Hat Matrix ($H$)**: $H = X(X^T X)^{-1} X^T$
*   **Covariance of $\hat{\beta}$**: $cov(\hat{\beta}) = \sigma^2 (X^T X)^{-1}$
*   **Chi-squared Statistic**: $(n-p) \frac{\hat{\sigma}^2}{\sigma^2} \sim \chi^2_{n-p}$

---

## Lecture 3: Inference in the Normal Linear Model

### 1. Distribution of the Variance Estimator ($\hat{\sigma}^2$)
*   **Estimator Definition**: $\hat{\sigma}^2 = \frac{\hat{\epsilon}^T \hat{\epsilon}}{n-p}$
*   **Chi-Squared Distribution**: $\frac{\hat{\epsilon}^T \hat{\epsilon}}{\sigma^2} \sim \chi^2_{n-p}$.
*   **Pivotal Quantity**: 
    $$\frac{\hat{\sigma}^2}{\sigma^2} \sim \frac{\chi^2_{n-p}}{n-p}$$

### 2. Inference for General Scalar Parameters ($c^T \beta$)
*   **Distribution of the Estimator**: $c^T \hat{\beta} \sim N(c^T \beta, \sigma^2 c^T (X^T X)^{-1} c)$.
*   **The T-Statistic**: 
    $$\frac{c^T \hat{\beta} - c^T \beta}{\sqrt{\hat{\sigma}^2 c^T (X^T X)^{-1} c}} \sim t_{n-p}$$
*   **Confidence Interval (CI)**: 
    $$c^T \hat{\beta} \pm t_{n-p}^{1-\alpha/2} \cdot SE(c^T \hat{\beta})$$
    where $SE(c^T \hat{\beta}) = \sqrt{\hat{\sigma}^2 c^T (X^T X)^{-1} c}$.

### 3. Inference for General Vector Hypotheses ($C\beta = \vec{a}$)
*   **Hypothesis**: $H_0: C\beta = \vec{a}$, where $C \in \mathbb{R}^{l \times p}$ is a full-rank matrix ($rank(C) = l \le p$).
*   **The F-Statistic**: 
    $$F = \frac{(C\hat{\beta} - \vec{a})^T [C(X^T X)^{-1} C^T]^{-1} (C\hat{\beta} - \vec{a})}{l \hat{\sigma}^2}$$
*   **Distribution**: Under $H_0$, $F \sim F_{l, n-p}$.
# Week 4 Notes

## Lecture 1: General Vector Hypothesis and Prediction

### 1. General Vector Hypothesis ($C\beta = \vec{a}$)
*   **Definition**: Testing a hypothesis about a linear combination of coefficients.
    *   $C \in \mathbb{R}^{l \times p}$ is a matrix of constants with rank $l \le p$.
    *   $H_0: C\beta = \vec{a}$, where $\vec{a}$ is a vector of hypothesized values.
*   **Test Statistic (F)**:
    $$F = \frac{(C\hat{\beta} - \vec{a})^T [C(X^TX)^{-1}C^T]^{-1} (C\hat{\beta} - \vec{a})}{l \hat{\sigma}^2}$$
*   **Distribution**: Under $H_0$, $F \sim F_{l, n-p}$.

### 2. Prediction in the NLM
*   **Goal**: Predict the response $y_{n+1}$ for a new input vector $x_{n+1}$.
*   **Best Guess**: $\hat{y}_{n+1} = x_{n+1}^T \hat{\beta}$.
*   **Sources of Uncertainty**: Estimation Error ($\beta$) and Random Error ($\epsilon_{n+1}$).

### 3. Prediction Intervals (PI) vs. Confidence Intervals (CI)
*   **Confidence Interval for $E(y_{n+1})$**: Estimates the mean response.
*   **Prediction Interval for $y_{n+1}$**: Estimates the actual value. Accounts for variance of $\epsilon_{n+1}$.
*   **Standard Error for Prediction ($\hat{pe}_{n+1}$)**:
    $$\hat{pe}_{n+1} = \hat{\sigma} \sqrt{1 + x_{n+1}^T (X^T X)^{-1} x_{n+1}}$$
*   **PI Formula**:
    $$x_{n+1}^T \hat{\beta} \pm t_{n-p, 1-\alpha/2} \cdot \hat{\sigma} \sqrt{1 + x_{n+1}^T (X^T X)^{-1} x_{n+1}}$$

---

## Lecture 2: Heteroskedastic Linear Model (HLM)

### 1. Heteroskedastic Linear Model (HLM)
*   **Model**: $Y_i = x_i^T \beta + \epsilon_i$
*   **Expected Error**: $E(\epsilon_i) = 0$
*   **Heteroskedastic Variance**: $Var(\epsilon_i) = \sigma_i^2$
*   **Independence**: $\epsilon_i \perp \epsilon_j \quad \forall i \neq j$
*   **Comparison**: NLM $\subset$ Gauss-Markov $\subset$ HLM.

### 2. Inference and Uncertainty for $\hat{\beta}$
*   **Unknown Variance**: Must estimate the variance of $\hat{\beta}$.
*   **Unknown Distribution**: Rely on asymptotics ($n \to \infty$) and the Central Limit Theorem.

### 3. Derivation of the Sandwich Variance
*   $\hat{\beta} - \beta = B_n^{-1} \xi_n$, where $B_n = \frac{1}{n} \sum_{i=1}^n x_i x_i^T$ and $\xi_n = \frac{1}{n} \sum_{i=1}^n x_i \epsilon_i$.
*   $Cov(\xi_n) = \frac{M_n}{n}$, where $M_n = \frac{1}{n} \sum_{i=1}^n \sigma_i^2 x_i x_i^T$.
*   **Sandwich Variance Formula**: $Cov(\hat{\beta}) = \frac{1}{n} B_n^{-1} M_n B_n^{-1}$.

### 4. Robust Estimation (The "Sandwich" Estimator)
*   **Estimated $M_n$**: $\hat{M}_n = \frac{1}{n} \sum_{i=1}^n \hat{\epsilon}_i^2 x_i x_i^T$
*   **Robust Covariance Estimator**: $\widehat{Cov}(\hat{\beta}) = \frac{1}{n} B_n^{-1} \hat{M}_n B_n^{-1}$.

---

## Lecture 3: HLM and Asymptotic Inference

### 1. HLM Basics and Asymptotic Distribution
*   **Expected Value**: $E(\hat{\beta}) = \beta$ (OLS remains unbiased).
*   **Exact Covariance**: $Cov(\hat{\beta}) = (X^T X)^{-1} (X^T \Omega X) (X^T X)^{-1}$, where $\Omega = diag(\sigma_1^2, \dots, \sigma_n^2)$.
*   **Asymptotic Normality**: As $n \to \infty$, $\hat{\beta} \sim N\left(\beta, \frac{1}{n} B_n^{-1} M_n B_n^{-1}\right)$.

### 2. The Sandwich Variance Estimator
*   $\widehat{Cov}(\hat{\beta}) = (X^T X)^{-1} X^T \hat{\Omega} X (X^T X)^{-1}$

### 3. Practical Inference
*   **Confidence Intervals**: $c^T \hat{\beta} \pm z_{1-\alpha/2} \cdot \sqrt{c^T \widehat{Cov}(\hat{\beta}) c}$.
*   **Hypothesis Testing**: $t = \frac{c^T \hat{\beta} - b}{\text{std. error}}$.

### 4. Small Sample Adjustments (HC0 - HC4)
*   **HC0**: $\hat{\epsilon}_i^2$ (The original White estimator).
*   **HC1**: $\frac{n}{n-p} \hat{\epsilon}_i^2$ (Degrees of freedom adjustment).
*   **HC2**: $\frac{\hat{\epsilon}_i^2}{1-h_{ii}}$ where $h_{ii}$ is the leverage.
*   **HC3 & HC4**: Refinements for high-leverage points.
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