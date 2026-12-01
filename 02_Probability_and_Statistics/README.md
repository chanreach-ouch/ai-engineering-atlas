# Module 02 — Probability and Statistics

## Overview
This module builds a rigorous, computational foundation in probability theory, statistical inference, estimation, and simulation for machine learning, data science, and quantitative finance. Every concept is developed from mathematical first principles, implemented from scratch in NumPy, verified against `scipy.stats`, and applied to realistic synthetic datasets.

## Prerequisites
- **Module 00**: NumPy vectorization (`M00-06`) and Pandas DataFrames (`M00-07`).
- **Module 01**: Basic calculus (derivatives and integrals for densities, MLE, and MAP; `M01-09` recommended for Lesson 11).

## Recommended Study Order
1. [01_Descriptive_Statistics_Population_and_Samples.ipynb](01_Descriptive_Statistics_Population_and_Samples.ipynb) — Location, spread, quantiles, skewness, kurtosis, Bessel's correction.
2. [02_Probability_Theory_and_Conditional_Probability.ipynb](02_Probability_Theory_and_Conditional_Probability.ipynb) — Kolmogorov axioms, joint/marginal/conditional probability, independence, Law of Total Probability.
3. [03_Bayes_Theorem_and_Bayesian_Updating.ipynb](03_Bayes_Theorem_and_Bayesian_Updating.ipynb) — Bayes' rule, base-rate fallacy, Beta-Binomial and Normal-Normal conjugate updating.
4. [04_Random_Variables_Expectation_Variance_Covariance.ipynb](04_Random_Variables_Expectation_Variance_Covariance.ipynb) — PMFs, PDFs, CDFs, expectation, variance, covariance, correlation vs causation.
5. [05_Discrete_Distributions_Bernoulli_Binomial_Poisson.ipynb](05_Discrete_Distributions_Bernoulli_Binomial_Poisson.ipynb) — Bernoulli, Binomial, Poisson, Geometric, and Poisson-Binomial convergence.
6. [06_Continuous_Distributions_Uniform_Normal_Exponential.ipynb](06_Continuous_Distributions_Uniform_Normal_Exponential.ipynb) — Uniform, Normal, Log-Normal, Exponential, Student-t, and Z-scores.
7. [07_Law_of_Large_Numbers_and_Central_Limit_Theorem.ipynb](07_Law_of_Large_Numbers_and_Central_Limit_Theorem.ipynb) — Weak/Strong LLN, Central Limit Theorem, Monte Carlo convergence rates.
8. [08_Sampling_Methods_and_Confidence_Intervals.ipynb](08_Sampling_Methods_and_Confidence_Intervals.ipynb) — Simple random vs stratified sampling, standard error, z/t confidence intervals.
9. [09_Hypothesis_Testing_PValues_and_TTests.ipynb](09_Hypothesis_Testing_PValues_and_TTests.ipynb) — Null/alternative hypotheses, Type I/II errors, power, p-values, Welch's & paired t-tests.
10. [10_ChiSquare_Tests_and_ANOVA.ipynb](10_ChiSquare_Tests_and_ANOVA.ipynb) — Chi-square goodness-of-fit & independence, one-way ANOVA, F-statistic, Bonferroni correction.
11. [11_Maximum_Likelihood_and_MAP_Estimation.ipynb](11_Maximum_Likelihood_and_MAP_Estimation.ipynb) — Log-likelihood, Fisher information, MLE vs MAP regularization connection (L2/L1).
12. [12_AB_Testing_Bootstrap_and_Monte_Carlo.ipynb](12_AB_Testing_Bootstrap_and_Monte_Carlo.ipynb) — Sample size planning, two-proportion z-test, non-parametric bootstrap, Monte Carlo simulation.
13. [13_Mini_Project_Financial_AB_Testing_and_Risk_Stats.ipynb](13_Mini_Project_Financial_AB_Testing_and_Risk_Stats.ipynb) — End-to-end A/B test, power analysis, bootstrap CIs, and Monte Carlo Value-at-Risk (VaR).

## Learning Objectives
- Quantify uncertainty using Kolmogorov probability axioms, conditional probability, and Bayesian updating.
- Derive and compute expectations, variances, covariances, and probability distributions in discrete and continuous settings.
- Apply LLN, CLT, confidence intervals, hypothesis tests, Chi-square tests, and ANOVA while checking statistical assumptions.
- Formulate MLE and MAP estimators and explain how priors map directly to L2/L1 regularization in machine learning.
- Design properly powered A/B experiments, compute bootstrap confidence intervals, and run Monte Carlo risk simulations.

## Practice, Solutions & Assessment
- Exercise starter code is located in **Section 11** of Notebooks `01`–`12`.
- Complete solutions for all lesson exercises are stored separately in [EXERCISE_SOLUTIONS.md](../solutions/02_Probability_and_Statistics/EXERCISE_SOLUTIONS.md).
- Complete the [Module 02 Assessment](ASSESSMENT.md) and check your answers against [Assessment Solutions](../solutions/02_Probability_and_Statistics/ASSESSMENT_SOLUTIONS.md).

## Completion Checklist
- [ ] Completed Lessons 01–12 and solved Beginner, Intermediate, and Advanced exercises
- [ ] Completed Mini-Project (`13_Mini_Project_Financial_AB_Testing_and_Risk_Stats.ipynb`)
- [ ] Passed Module 02 Assessment (>= 80% self-grade)
- [ ] Verified all 13 notebooks execute cleanly top-to-bottom without errors
