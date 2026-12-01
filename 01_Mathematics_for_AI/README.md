# Module 01 — Mathematics for AI

## Overview
This module builds the linear algebra, multivariable calculus, and numerical optimization foundations that power modern machine learning, deep learning, and large language models. Rather than treating math as abstract symbol manipulation, every lesson connects geometric intuition, exact derivations, pure-NumPy implementations, finite-difference verification, and real AI applications.

## Prerequisites
- Completion of Module 00, especially [NumPy Arrays, Broadcasting, and Vectorization](../00_Python_and_Environment/06_NumPy_Arrays_Broadcasting_and_Vectorization.ipynb).
- Comfort writing Python functions, loops, and NumPy array operations.

## Recommended Study Order
1. [01_Scalars_Vectors_Matrices_and_Tensors.ipynb](01_Scalars_Vectors_Matrices_and_Tensors.ipynb) — Tensor rank, shapes, strides, Einstein summation, and batch dimensions
2. [02_Vector_Operations_Dot_Products_and_Norms.ipynb](02_Vector_Operations_Dot_Products_and_Norms.ipynb) — Inner products, cosine similarity, $L_1/L_2/L_\infty$ norms, Cauchy-Schwarz
3. [03_Matrix_Multiplication_and_Linear_Transformations.ipynb](03_Matrix_Multiplication_and_Linear_Transformations.ipynb) — Geometric transformations, rotations, projections, and linear layers
4. [04_Linear_Independence_Rank_and_Orthogonality.ipynb](04_Linear_Independence_Rank_and_Orthogonality.ipynb) — Basis, column/null spaces, Gram-Schmidt, QR factorization, projections
5. [05_Determinants_Inverses_and_Linear_Systems.ipynb](05_Determinants_Inverses_and_Linear_Systems.ipynb) — Gaussian elimination, conditioning, pseudoinverse, OLS normal equations
6. [06_Eigenvalues_Eigenvectors_and_Eigendecomposition.ipynb](06_Eigenvalues_Eigenvectors_and_Eigendecomposition.ipynb) — Spectral theorem, power iteration, covariance diagonalization
7. [07_Singular_Value_Decomposition_and_PSD_Matrices.ipynb](07_Singular_Value_Decomposition_and_PSD_Matrices.ipynb) — SVD, Eckart-Young low-rank approximation, positive semi-definite matrices
8. [08_Limits_Derivatives_and_Partial_Derivatives.ipynb](08_Limits_Derivatives_and_Partial_Derivatives.ipynb) — Limits, directional derivatives, partial derivatives, finite-difference checks
9. [09_Chain_Rule_Gradients_and_Jacobians.ipynb](09_Chain_Rule_Gradients_and_Jacobians.ipynb) — Multivariable chain rule, Jacobians, vector-Jacobian products (backpropagation)
10. [10_Hessian_Matrices_and_Taylor_Approximation.ipynb](10_Hessian_Matrices_and_Taylor_Approximation.ipynb) — First/second-order Taylor expansions, Hessians, curvature, saddle points
11. [11_Convex_and_NonConvex_Optimization.ipynb](11_Convex_and_NonConvex_Optimization.ipynb) — Convex sets/functions, Jensen's inequality, KKT/stationarity, loss landscapes
12. [12_Gradient_Descent_SGD_and_MiniBatch.ipynb](12_Gradient_Descent_SGD_and_MiniBatch.ipynb) — Batch GD, SGD, mini-batch variance, step-size stability bounds
13. [13_Momentum_RMSProp_and_Adam.ipynb](13_Momentum_RMSProp_and_Adam.ipynb) — Heavy-ball momentum, adaptive scaling, RMSProp, Adam bias correction
14. [14_Learning_Rate_Schedules_and_Numerical_Stability.ipynb](14_Learning_Rate_Schedules_and_Numerical_Stability.ipynb) — Warmup, cosine annealing, log-sum-exp, gradient clipping, floating-point hygiene
15. [15_Mini_Project_Optimization_Library_From_Scratch.ipynb](15_Mini_Project_Optimization_Library_From_Scratch.ipynb) — Reusable pure-NumPy optimizer suite benchmarked on Rosenbrock & logistic regression

## Learning Objectives
- Represent data batches, images, and sequences cleanly as tensors and express contractions with `np.einsum`.
- Analyze linear systems, subspaces, orthogonality, condition numbers, eigendecomposition, and SVD both geometrically and numerically.
- Derive gradients, Jacobians, Hessians, and second-order Taylor approximations—and verify every analytical gradient against central finite differences.
- Distinguish convex vs. non-convex optimization geometry, saddle points, and conditioning effects.
- Implement SGD, Momentum, RMSProp, Adam, learning rate schedules, and gradient clipping from scratch in pure NumPy.

## Practice, Solutions & Assessment
- Exercise starter code lives in **Section 11** of notebooks `01`–`14` (without inline answers).
- Reference solutions are in [EXERCISE_SOLUTIONS.md](../solutions/01_Mathematics_for_AI/EXERCISE_SOLUTIONS.md).
- Complete [ASSESSMENT.md](ASSESSMENT.md) independently and verify against [ASSESSMENT_SOLUTIONS.md](../solutions/01_Mathematics_for_AI/ASSESSMENT_SOLUTIONS.md).

## Completion Checklist
- [ ] Completed Lessons `01`–`14` and verified all code cells execute cleanly
- [ ] Solved Beginner, Intermediate, and Advanced exercises in Section 11 of `01`–`14`
- [ ] Built and benchmarked the pure-NumPy optimization library in `15_Mini_Project_Optimization_Library_From_Scratch.ipynb`
- [ ] Scored >= 80% on the Module 01 Assessment
