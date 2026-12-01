# Module 04 — Supervised Machine Learning

## Overview
Supervised machine learning maps labeled input features $X \in \mathbb{R}^{n \times d}$ to continuous targets $y \in \mathbb{R}$ (regression) or discrete labels $y \in \{0, \dots, K-1\}$ (classification) by minimizing regularized empirical risk while controlling the bias–variance tradeoff and preventing data leakage. This module takes you from Ordinary Least Squares and generalized linear models through nonparametric geometry, probabilistic generative classifiers, decision trees, maximum-margin SVMs, and modern gradient-boosted ensembles, culminating in an end-to-end credit risk mini-project.

## Prerequisites
- [Module 01 — Mathematics for AI](../01_Mathematics_for_AI/README.md) (vectors, matrix inverses, SVD, gradients, Hessians, optimization)
- [Module 02 — Probability & Statistics](../02_Probability_and_Statistics/README.md) (Bayes' theorem, MLE, distributions, hypothesis testing)
- [Module 03 — Data Science & Preprocessing](../03_Data_Science_and_Preprocessing/README.md) (leakage-free splitting, scaling, encoding, imbalanced evaluation)

## Recommended Study Order
1. [01_Simple_Linear_Regression.ipynb](01_Simple_Linear_Regression.ipynb)
2. [02_Multiple_Linear_Regression_and_Normal_Equation.ipynb](02_Multiple_Linear_Regression_and_Normal_Equation.ipynb)
3. [03_Polynomial_Regression.ipynb](03_Polynomial_Regression.ipynb)
4. [04_Ridge_Lasso_and_ElasticNet_Regression.ipynb](04_Ridge_Lasso_and_ElasticNet_Regression.ipynb)
5. [05_Logistic_Regression.ipynb](05_Logistic_Regression.ipynb)
6. [06_Softmax_Regression_Multiclass.ipynb](06_Softmax_Regression_Multiclass.ipynb)
7. [07_K_Nearest_Neighbors.ipynb](07_K_Nearest_Neighbors.ipynb)
8. [08_Naive_Bayes_Classifiers.ipynb](08_Naive_Bayes_Classifiers.ipynb)
9. [09_Decision_Trees_Classification_Gini_Entropy.ipynb](09_Decision_Trees_Classification_Gini_Entropy.ipynb)
10. [10_Decision_Trees_Regression.ipynb](10_Decision_Trees_Regression.ipynb)
11. [11_Random_Forest_and_Extra_Trees.ipynb](11_Random_Forest_and_Extra_Trees.ipynb)
12. [12_Support_Vector_Machines_Maximum_Margin.ipynb](12_Support_Vector_Machines_Maximum_Margin.ipynb)
13. [13_Kernel_SVM_and_Support_Vector_Regression.ipynb](13_Kernel_SVM_and_Support_Vector_Regression.ipynb)
14. [14_Bagging_and_AdaBoost.ipynb](14_Bagging_and_AdaBoost.ipynb)
15. [15_Gradient_Boosting_Machines.ipynb](15_Gradient_Boosting_Machines.ipynb)
16. [16_XGBoost_LightGBM_and_CatBoost.ipynb](16_XGBoost_LightGBM_and_CatBoost.ipynb)
17. [17_Voting_and_Stacking_Ensembles.ipynb](17_Voting_and_Stacking_Ensembles.ipynb)
18. [18_Mini_Project_Credit_Scoring_and_Loan_Default.ipynb](18_Mini_Project_Credit_Scoring_and_Loan_Default.ipynb)

## Learning Objectives
- Derive and implement linear, polynomial, regularized (`Ridge`, `Lasso`, `ElasticNet`), logistic, and softmax models from scratch using closed-form solvers, gradient descent, coordinate descent, and finite-difference gradient verification.
- Contrast parametric (`Linear`, `Logistic`, `Naive Bayes`) vs nonparametric (`KNN`, `CART`, `Kernel SVM`) hypotheses and explain how regularization, margin width, tree depth, bagging, and boosting govern bias and variance.
- Build leakage-free `scikit-learn` `Pipeline` + `ColumnTransformer` workflows for classification and regression, verify gradient-boosted tabular models (`GradientBoosting`, `HistGradientBoosting`, `XGBoost`), and optimize decision thresholds under asymmetric business costs.

## Practice, Solutions & Assessment
- Exercise solutions: [EXERCISE_SOLUTIONS.md](../solutions/04_Supervised_Machine_Learning/EXERCISE_SOLUTIONS.md)
- Module Assessment: [ASSESSMENT.md](ASSESSMENT.md) and [ASSESSMENT_SOLUTIONS.md](../solutions/04_Supervised_Machine_Learning/ASSESSMENT_SOLUTIONS.md)

## Completion Checklist
- [ ] Completed Lessons 01–06 (Linear, Regularized, and Generalized Linear Models)
- [ ] Completed Lessons 07–11 (KNN, Naive Bayes, Decision Trees, Random Forests)
- [ ] Completed Lessons 12–17 (SVMs, Kernels, Bagging, Boosting, Stacking)
- [ ] Completed Credit Scoring & Loan Default Mini-Project (`18_Mini_Project_Credit_Scoring_and_Loan_Default.ipynb`)
- [ ] Passed Module 04 Assessment
