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
