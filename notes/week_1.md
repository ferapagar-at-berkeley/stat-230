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
