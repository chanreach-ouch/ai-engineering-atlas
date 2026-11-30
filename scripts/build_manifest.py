"""Generate configs/curriculum_manifest.json for AI Engineering: Zero to Advanced."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs" / "curriculum_manifest.json"


def _entry(
    nb_id: str,
    module: str,
    title: str,
    filename: str,
    difficulty: str,
    prereqs: List[str],
    hours: float,
    required: bool,
    tracks: List[str],
    kind: str = "lesson",
) -> Dict[str, Any]:
    return {
        "notebook_id": nb_id,
        "module": module,
        "title": title,
        "file_path": f"{module}/{filename}",
        "kind": kind,
        "difficulty": difficulty,
        "prerequisites": prereqs,
        "estimated_hours": hours,
        "required": required,
        "career_tracks": tracks,
        "implementation_status": "pending",
        "execution_status": "not_run",
    }


ALL_TRACKS = [
    "Data Scientist",
    "AI/ML Engineer",
    "LLM Engineer",
    "Computer Vision Engineer",
    "Data Engineer",
    "Financial Data Scientist",
]


def build_curriculum() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    # Module 00
    m00 = [
        ("M00-01", "Python Fundamentals and Control Flow", "01_Python_Fundamentals_and_Control_Flow.ipynb", "beginner", [], 2.0, True, ALL_TRACKS, "lesson"),
        ("M00-02", "Functions, Scope, and Functional Patterns", "02_Functions_Scope_and_Functional_Patterns.ipynb", "beginner", ["M00-01"], 2.0, True, ALL_TRACKS, "lesson"),
        ("M00-03", "Object-Oriented Programming for ML", "03_Object_Oriented_Programming_for_ML.ipynb", "beginner", ["M00-02"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M00-04", "Iterators, Generators, Exceptions, and File Handling", "04_Iterators_Generators_Exceptions_and_Files.ipynb", "beginner", ["M00-02"], 2.0, True, ALL_TRACKS, "lesson"),
        ("M00-05", "Type Hints, Testing, and Debugging", "05_Type_Hints_Testing_and_Debugging.ipynb", "beginner", ["M00-03", "M00-04"], 2.0, True, ALL_TRACKS, "lesson"),
        ("M00-06", "NumPy Arrays, Broadcasting, and Vectorization", "06_NumPy_Arrays_Broadcasting_and_Vectorization.ipynb", "beginner", ["M00-01"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M00-07", "Pandas DataFrames and Tabular Analysis", "07_Pandas_DataFrames_and_Analysis.ipynb", "beginner", ["M00-06"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M00-08", "Data Visualization with Matplotlib and Seaborn", "08_Data_Visualization_Matplotlib_and_Seaborn.ipynb", "beginner", ["M00-07"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M00-09", "Development Environment, Git, VS Code, and Performance", "09_Dev_Environment_Git_Venv_VSCode_and_Performance.ipynb", "beginner", ["M00-05"], 2.0, True, ALL_TRACKS, "lesson"),
        ("M00-10", "Mini-Project: Exploratory Data Analysis on Business Dataset", "10_Mini_Project_Business_EDA.ipynb", "beginner", ["M00-07", "M00-08"], 3.5, True, ALL_TRACKS, "mini_project"),
    ]
    for row in m00:
        items.append(_entry(row[0], "00_Python_and_Environment", *row[1:]))

    # Module 01
    m01 = [
        ("M01-01", "Scalars, Vectors, Matrices, and Tensors", "01_Scalars_Vectors_Matrices_and_Tensors.ipynb", "beginner", ["M00-06"], 2.0, True, ALL_TRACKS, "lesson"),
        ("M01-02", "Vector Operations, Dot Products, and Norms", "02_Vector_Operations_Dot_Products_and_Norms.ipynb", "beginner", ["M01-01"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M01-03", "Matrix Multiplication and Linear Transformations", "03_Matrix_Multiplication_and_Linear_Transformations.ipynb", "beginner", ["M01-02"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M01-04", "Linear Independence, Rank, and Orthogonality", "04_Linear_Independence_Rank_and_Orthogonality.ipynb", "intermediate", ["M01-03"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M01-05", "Determinants, Matrix Inverses, and Linear Systems", "05_Determinants_Inverses_and_Linear_Systems.ipynb", "intermediate", ["M01-04"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M01-06", "Eigenvalues, Eigenvectors, and Eigendecomposition", "06_Eigenvalues_Eigenvectors_and_Eigendecomposition.ipynb", "intermediate", ["M01-05"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M01-07", "Singular Value Decomposition and Positive Definite Matrices", "07_Singular_Value_Decomposition_and_PSD_Matrices.ipynb", "intermediate", ["M01-06"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M01-08", "Limits, Derivatives, and Partial Derivatives", "08_Limits_Derivatives_and_Partial_Derivatives.ipynb", "beginner", ["M00-06"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M01-09", "Chain Rule, Gradients, and Jacobian Matrices", "09_Chain_Rule_Gradients_and_Jacobians.ipynb", "intermediate", ["M01-03", "M01-08"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M01-10", "Hessian Matrices and Taylor Approximation", "10_Hessian_Matrices_and_Taylor_Approximation.ipynb", "intermediate", ["M01-09"], 2.5, True, ["Data Scientist", "AI/ML Engineer", "LLM Engineer", "Financial Data Scientist"], "lesson"),
        ("M01-11", "Convex and Non-Convex Optimization", "11_Convex_and_NonConvex_Optimization.ipynb", "intermediate", ["M01-07", "M01-10"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M01-12", "Gradient Descent, SGD, and Mini-Batch Gradient Descent", "12_Gradient_Descent_SGD_and_MiniBatch.ipynb", "intermediate", ["M01-09", "M01-11"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M01-13", "Momentum, RMSProp, and Adam Optimizers", "13_Momentum_RMSProp_and_Adam.ipynb", "intermediate", ["M01-12"], 3.0, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M01-14", "Learning Rate Schedules and Numerical Stability", "14_Learning_Rate_Schedules_and_Numerical_Stability.ipynb", "intermediate", ["M01-13"], 2.5, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M01-15", "Mini-Project: Mathematical Optimization Library from Scratch", "15_Mini_Project_Optimization_Library_From_Scratch.ipynb", "intermediate", ["M01-12", "M01-13"], 4.0, True, ALL_TRACKS, "mini_project"),
    ]
    for row in m01:
        items.append(_entry(row[0], "01_Mathematics_for_AI", *row[1:]))

    # Module 02
    m02 = [
        ("M02-01", "Descriptive Statistics, Population, and Samples", "01_Descriptive_Statistics_Population_and_Samples.ipynb", "beginner", ["M00-06", "M00-07"], 2.0, True, ALL_TRACKS, "lesson"),
        ("M02-02", "Probability Theory and Conditional Probability", "02_Probability_Theory_and_Conditional_Probability.ipynb", "beginner", ["M02-01"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M02-03", "Bayes Theorem and Bayesian Inference", "03_Bayes_Theorem_and_Bayesian_Updating.ipynb", "intermediate", ["M02-02"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M02-04", "Random Variables, Expectation, Variance, and Covariance", "04_Random_Variables_Expectation_Variance_Covariance.ipynb", "beginner", ["M02-02"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M02-05", "Discrete Distributions: Bernoulli, Binomial, and Poisson", "05_Discrete_Distributions_Bernoulli_Binomial_Poisson.ipynb", "beginner", ["M02-04"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M02-06", "Continuous Distributions: Uniform, Normal, and Exponential", "06_Continuous_Distributions_Uniform_Normal_Exponential.ipynb", "beginner", ["M02-04"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M02-07", "Law of Large Numbers and Central Limit Theorem", "07_Law_of_Large_Numbers_and_Central_Limit_Theorem.ipynb", "intermediate", ["M02-05", "M02-06"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M02-08", "Sampling Methods and Confidence Intervals", "08_Sampling_Methods_and_Confidence_Intervals.ipynb", "intermediate", ["M02-07"], 2.5, True, ["Data Scientist", "Financial Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M02-09", "Hypothesis Testing, P-Values, and T-Tests", "09_Hypothesis_Testing_PValues_and_TTests.ipynb", "intermediate", ["M02-08"], 3.0, True, ["Data Scientist", "Financial Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M02-10", "Chi-Square Tests and ANOVA", "10_ChiSquare_Tests_and_ANOVA.ipynb", "intermediate", ["M02-09"], 2.5, True, ["Data Scientist", "Financial Data Scientist"], "lesson"),
        ("M02-11", "Maximum Likelihood and Maximum A Posteriori Estimation", "11_Maximum_Likelihood_and_MAP_Estimation.ipynb", "intermediate", ["M02-03", "M01-09"], 3.0, True, ["Data Scientist", "AI/ML Engineer", "LLM Engineer", "Financial Data Scientist"], "lesson"),
        ("M02-12", "A/B Testing, Bootstrap Methods, and Monte Carlo Simulation", "12_AB_Testing_Bootstrap_and_Monte_Carlo.ipynb", "intermediate", ["M02-09"], 3.0, True, ["Data Scientist", "Financial Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M02-13", "Mini-Project: Statistical Analysis and A/B Testing for Finance & E-Commerce", "13_Mini_Project_Financial_AB_Testing_and_Risk_Stats.ipynb", "intermediate", ["M02-09", "M02-12"], 4.0, True, ["Data Scientist", "Financial Data Scientist"], "mini_project"),
    ]
    for row in m02:
        items.append(_entry(row[0], "02_Probability_and_Statistics", *row[1:]))

    # Module 03
    m03 = [
        ("M03-01", "Data Science Lifecycle and Structured vs Unstructured Data", "01_Data_Science_Lifecycle_and_Data_Types.ipynb", "beginner", ["M00-07"], 2.0, True, ALL_TRACKS, "lesson"),
        ("M03-02", "SQL Fundamentals and Joins for Data Science", "02_SQL_Fundamentals_and_Joins_for_Data_Science.ipynb", "beginner", ["M03-01"], 2.5, True, ["Data Scientist", "Data Engineer", "Financial Data Scientist"], "lesson"),
        ("M03-03", "SQL Common Table Expressions and Window Functions", "03_SQL_CTEs_and_Window_Functions.ipynb", "intermediate", ["M03-02"], 3.0, True, ["Data Scientist", "Data Engineer", "Financial Data Scientist"], "lesson"),
        ("M03-04", "Systematic Exploratory Data Analysis Workflow", "04_Exploratory_Data_Analysis_Systematic_Workflow.ipynb", "beginner", ["M00-08", "M02-01"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M03-05", "Missing Values, Duplicates, and Outlier Detection", "05_Missing_Values_Duplicates_and_Outlier_Detection.ipynb", "intermediate", ["M03-04"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M03-06", "Feature Scaling, Normalization, and Standardization", "06_Feature_Scaling_Normalization_and_Standardization.ipynb", "beginner", ["M03-05"], 2.0, True, ALL_TRACKS, "lesson"),
        ("M03-07", "Categorical Encoding and Data Transformations", "07_Categorical_Encoding_and_Data_Transformations.ipynb", "intermediate", ["M03-06"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M03-08", "Feature Engineering and Feature Selection", "08_Feature_Engineering_and_Feature_Selection.ipynb", "intermediate", ["M03-07"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M03-09", "Data Quality Validation and Data Leakage Prevention", "09_Data_Quality_Validation_and_Leakage_Prevention.ipynb", "intermediate", ["M03-06"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M03-10", "Handling Imbalanced Datasets", "10_Handling_Imbalanced_Datasets.ipynb", "intermediate", ["M03-09"], 2.5, True, ["Data Scientist", "AI/ML Engineer", "Financial Data Scientist"], "lesson"),
        ("M03-11", "Business Storytelling and Visual Communication", "11_Business_Storytelling_and_Visual_Communication.ipynb", "beginner", ["M03-04"], 2.0, True, ["Data Scientist", "Financial Data Scientist"], "lesson"),
        ("M03-12", "Mini-Project: End-to-End Banking Customer Data Analysis", "12_Mini_Project_Banking_Customer_Data_Analysis.ipynb", "intermediate", ["M03-05", "M03-08", "M03-09"], 4.0, True, ALL_TRACKS, "mini_project"),
    ]
    for row in m03:
        items.append(_entry(row[0], "03_Data_Science_and_Preprocessing", *row[1:]))

    # Module 04
    m04 = [
        ("M04-01", "Simple Linear Regression", "01_Simple_Linear_Regression.ipynb", "beginner", ["M01-12", "M03-06"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M04-02", "Multiple Linear Regression and Normal Equation", "02_Multiple_Linear_Regression_and_Normal_Equation.ipynb", "intermediate", ["M04-01", "M01-05"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M04-03", "Polynomial Regression", "03_Polynomial_Regression.ipynb", "intermediate", ["M04-02"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M04-04", "Ridge, Lasso, and Elastic Net Regression", "04_Ridge_Lasso_and_ElasticNet_Regression.ipynb", "intermediate", ["M04-03"], 3.0, True, ["Data Scientist", "AI/ML Engineer", "Financial Data Scientist"], "lesson"),
        ("M04-05", "Logistic Regression", "05_Logistic_Regression.ipynb", "intermediate", ["M04-02", "M02-11"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M04-06", "Softmax Regression for Multiclass Classification", "06_Softmax_Regression_Multiclass.ipynb", "intermediate", ["M04-05"], 2.5, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M04-07", "K-Nearest Neighbors", "07_K_Nearest_Neighbors.ipynb", "beginner", ["M01-02", "M03-06"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M04-08", "Naive Bayes Classifiers", "08_Naive_Bayes_Classifiers.ipynb", "intermediate", ["M02-03"], 2.5, True, ["Data Scientist", "AI/ML Engineer", "LLM Engineer"], "lesson"),
        ("M04-09", "Decision Trees for Classification (Gini & Entropy)", "09_Decision_Trees_Classification_Gini_Entropy.ipynb", "intermediate", ["M04-05"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M04-10", "Decision Trees for Regression", "10_Decision_Trees_Regression.ipynb", "intermediate", ["M04-09"], 2.5, True, ["Data Scientist", "AI/ML Engineer", "Financial Data Scientist"], "lesson"),
        ("M04-11", "Random Forest and Extra Trees", "11_Random_Forest_and_Extra_Trees.ipynb", "intermediate", ["M04-09", "M04-10"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M04-12", "Support Vector Machines and Maximum-Margin Classification", "12_Support_Vector_Machines_Maximum_Margin.ipynb", "intermediate", ["M01-11", "M04-05"], 3.0, True, ["Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M04-13", "Kernel SVM and Support Vector Regression", "13_Kernel_SVM_and_Support_Vector_Regression.ipynb", "advanced", ["M04-12"], 3.0, False, ["Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M04-14", "Bagging and AdaBoost", "14_Bagging_and_AdaBoost.ipynb", "intermediate", ["M04-09"], 2.5, True, ["Data Scientist", "AI/ML Engineer", "Financial Data Scientist"], "lesson"),
        ("M04-15", "Gradient Boosting Machines", "15_Gradient_Boosting_Machines.ipynb", "intermediate", ["M04-14", "M04-10"], 3.5, True, ["Data Scientist", "AI/ML Engineer", "Financial Data Scientist"], "lesson"),
        ("M04-16", "XGBoost, LightGBM, and CatBoost", "16_XGBoost_LightGBM_and_CatBoost.ipynb", "intermediate", ["M04-15"], 3.5, True, ["Data Scientist", "AI/ML Engineer", "Financial Data Scientist"], "lesson"),
        ("M04-17", "Voting and Stacking Ensembles", "17_Voting_and_Stacking_Ensembles.ipynb", "intermediate", ["M04-11", "M04-16"], 2.5, False, ["Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M04-18", "Mini-Project: Credit Scoring and Loan Default Prediction", "18_Mini_Project_Credit_Scoring_and_Loan_Default.ipynb", "intermediate", ["M04-05", "M04-16"], 4.5, True, ["Data Scientist", "Financial Data Scientist", "AI/ML Engineer"], "mini_project"),
    ]
    for row in m04:
        items.append(_entry(row[0], "04_Supervised_Machine_Learning", *row[1:]))

    # Module 05
    m05 = [
        ("M05-01", "Unsupervised Learning Fundamentals and Distance Metrics", "01_Unsupervised_Learning_and_Distance_Metrics.ipynb", "beginner", ["M01-02", "M03-06"], 2.0, True, ALL_TRACKS, "lesson"),
        ("M05-02", "K-Means Clustering and K-Means++", "02_KMeans_and_KMeans_PlusPlus.ipynb", "intermediate", ["M05-01"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M05-03", "Hierarchical Clustering", "03_Hierarchical_Clustering.ipynb", "intermediate", ["M05-01"], 2.5, True, ["Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M05-04", "DBSCAN and HDBSCAN", "04_DBSCAN_and_HDBSCAN.ipynb", "intermediate", ["M05-02"], 2.5, True, ["Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M05-05", "Gaussian Mixture Models and Expectation-Maximization", "05_Gaussian_Mixture_Models_and_EM.ipynb", "advanced", ["M02-11", "M05-02"], 3.5, True, ["Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M05-06", "Principal Component Analysis (PCA)", "06_Principal_Component_Analysis.ipynb", "intermediate", ["M01-06", "M01-07"], 3.0, True, ALL_TRACKS, "lesson"),
        ("M05-07", "Independent Component Analysis (ICA)", "07_Independent_Component_Analysis.ipynb", "advanced", ["M05-06"], 2.5, False, ["Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M05-08", "t-SNE and UMAP Manifold Visualization", "08_tSNE_and_UMAP_Manifold_Visualization.ipynb", "intermediate", ["M05-06"], 2.5, True, ["Data Scientist", "AI/ML Engineer", "LLM Engineer"], "lesson"),
        ("M05-09", "Anomaly Detection: Isolation Forest, LOF, and One-Class SVM", "09_Anomaly_Detection_IsolationForest_LOF_OneClassSVM.ipynb", "intermediate", ["M05-01"], 3.0, True, ["Data Scientist", "AI/ML Engineer", "Financial Data Scientist"], "lesson"),
        ("M05-10", "Association Rule Mining and Apriori Algorithm", "10_Association_Rules_and_Apriori.ipynb", "intermediate", ["M02-02"], 2.0, False, ["Data Scientist"], "lesson"),
        ("M05-11", "Mini-Project: Customer Segmentation and Transaction Anomaly Detection", "11_Mini_Project_Customer_Segmentation_and_Anomaly_Detection.ipynb", "intermediate", ["M05-02", "M05-06", "M05-09"], 4.0, True, ["Data Scientist", "Financial Data Scientist"], "mini_project"),
    ]
    for row in m05:
        items.append(_entry(row[0], "05_Unsupervised_Machine_Learning", *row[1:]))

    # Module 06
    m06 = [
        ("M06-01", "Problem Formulation and Baseline Models", "01_Problem_Formulation_and_Baseline_Models.ipynb", "intermediate", ["M04-05"], 2.0, True, ALL_TRACKS, "lesson"),
        ("M06-02", "Bias-Variance Trade-off and Learning Curves", "02_Bias_Variance_Tradeoff_and_Learning_Curves.ipynb", "intermediate", ["M04-03"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M06-03", "Train-Validation-Test Splitting, Stratified and Group CV", "03_Splitting_Strategies_and_Cross_Validation.ipynb", "intermediate", ["M03-09", "M06-01"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M06-04", "Hyperparameter Optimization: Grid, Random, Bayesian, Optuna", "04_Hyperparameter_Tuning_Grid_Random_Bayesian_Optuna.ipynb", "intermediate", ["M06-03"], 3.0, True, ["Data Scientist", "AI/ML Engineer", "Financial Data Scientist"], "lesson"),
        ("M06-05", "Scikit-learn Pipelines and ColumnTransformers", "05_Scikit_Learn_Pipelines_and_ColumnTransformers.ipynb", "intermediate", ["M03-07", "M06-03"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M06-06", "Class Imbalance, SMOTE, and Their Limitations", "06_Class_Imbalance_SMOTE_and_Limitations.ipynb", "intermediate", ["M03-10", "M06-03"], 2.5, True, ["Data Scientist", "Financial Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M06-07", "Threshold Optimization and Probability Calibration", "07_Threshold_Optimization_and_Probability_Calibration.ipynb", "intermediate", ["M04-05", "M06-06"], 3.0, True, ["Data Scientist", "Financial Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M06-08", "Model Explainability: Permutation Importance, SHAP, and LIME", "08_Explainability_Feature_Permutation_SHAP_LIME.ipynb", "intermediate", ["M04-16", "M06-05"], 3.0, True, ["Data Scientist", "Financial Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M06-09", "Error Analysis and Principled Model Selection", "09_Error_Analysis_and_Model_Selection.ipynb", "intermediate", ["M06-02", "M06-08"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M06-10", "Model Fairness, Robustness, and Reproducibility", "10_Fairness_Robustness_and_Reproducibility.ipynb", "intermediate", ["M06-07", "M06-08"], 2.5, True, ALL_TRACKS, "lesson"),
        ("M06-11", "Mini-Project: Production-Quality Fraud Detection with Explainability", "11_Mini_Project_Production_Fraud_Detection_Explainable.ipynb", "intermediate", ["M06-05", "M06-07", "M06-08"], 4.5, True, ["Data Scientist", "Financial Data Scientist", "AI/ML Engineer"], "mini_project"),
    ]
    for row in m06:
        items.append(_entry(row[0], "06_Applied_Machine_Learning", *row[1:]))

    # Module 07
    m07 = [
        ("M07-01", "Time-Series Fundamentals: Trends, Seasonality, Cycles, and Noise", "01_Time_Series_Fundamentals_Trends_Seasonality_Noise.ipynb", "beginner", ["M00-07", "M02-01"], 2.5, True, ["Data Scientist", "Financial Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M07-02", "Stationarity, ADF/KPSS Tests, and Decomposition", "02_Stationarity_ADF_KPSS_and_Decomposition.ipynb", "intermediate", ["M07-01", "M02-09"], 3.0, True, ["Data Scientist", "Financial Data Scientist"], "lesson"),
        ("M07-03", "ACF, PACF, and Naive / Seasonal-Naive Baselines", "03_ACF_PACF_and_Naive_Baselines.ipynb", "intermediate", ["M07-02"], 2.5, True, ["Data Scientist", "Financial Data Scientist"], "lesson"),
        ("M07-04", "Moving Averages, Exponential Smoothing, and Holt-Winters", "04_Moving_Averages_Exponential_Smoothing_HoltWinters.ipynb", "intermediate", ["M07-03"], 3.0, True, ["Data Scientist", "Financial Data Scientist"], "lesson"),
        ("M07-05", "AR, MA, and ARMA Models", "05_AR_MA_and_ARMA_Models.ipynb", "intermediate", ["M07-03"], 3.0, True, ["Data Scientist", "Financial Data Scientist"], "lesson"),
        ("M07-06", "ARIMA, SARIMA, and SARIMAX", "06_ARIMA_SARIMA_and_SARIMAX.ipynb", "intermediate", ["M07-05"], 3.5, True, ["Data Scientist", "Financial Data Scientist"], "lesson"),
        ("M07-07", "VAR, VARX, Cointegration, and VECM", "07_VAR_VARX_Cointegration_and_VECM.ipynb", "advanced", ["M07-06"], 3.5, False, ["Financial Data Scientist"], "lesson"),
        ("M07-08", "Financial Volatility Modeling: ARCH and GARCH", "08_Financial_Volatility_ARCH_and_GARCH.ipynb", "advanced", ["M07-05"], 3.0, True, ["Financial Data Scientist"], "lesson"),
        ("M07-09", "Prophet and Additive Forecasting Models", "09_Prophet_and_Additive_Forecasting_Models.ipynb", "intermediate", ["M07-04"], 2.5, False, ["Data Scientist", "Financial Data Scientist"], "lesson"),
        ("M07-10", "ML Forecasting: Lag/Rolling Features with XGBoost & LightGBM", "10_ML_Forecasting_Lags_Rolling_XGBoost_LightGBM.ipynb", "intermediate", ["M07-03", "M04-16"], 3.0, True, ["Data Scientist", "Financial Data Scientist", "AI/ML Engineer"], "lesson"),
        ("M07-11", "Deep Learning Forecasting: LSTM, Multivariate, and Multi-Step", "11_Deep_Learning_Forecasting_LSTM_Multivariate_MultiStep.ipynb", "advanced", ["M07-10", "M08-09"], 3.5, False, ["AI/ML Engineer", "Financial Data Scientist"], "lesson"),
        ("M07-12", "Walk-Forward Validation, Prediction Intervals, and Market Limitations", "12_Walk_Forward_Validation_Intervals_and_Risk_Limitations.ipynb", "intermediate", ["M07-06", "M07-10"], 3.0, True, ["Data Scientist", "Financial Data Scientist"], "lesson"),
        ("M07-13", "Mini-Project: Financial Forecasting and Risk Analytics System", "13_Mini_Project_Financial_Forecasting_and_Risk_Analytics.ipynb", "intermediate", ["M07-06", "M07-10", "M07-12"], 4.5, True, ["Data Scientist", "Financial Data Scientist"], "mini_project"),
    ]
    for row in m07:
        items.append(_entry(row[0], "07_Time_Series_and_Financial_Forecasting", *row[1:]))

    # Module 08
    m08 = [
        ("M08-01", "Perceptron and Artificial Neural Networks", "01_Perceptron_and_Artificial_Neural_Networks.ipynb", "beginner", ["M01-03", "M04-05"], 2.5, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-02", "Multilayer Perceptron, Forward Propagation, and Computational Graphs", "02_MLP_Forward_Propagation_and_Computational_Graphs.ipynb", "intermediate", ["M08-01"], 3.0, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-03", "Backpropagation and Automatic Differentiation from Scratch", "03_Backpropagation_and_Autodiff_From_Scratch.ipynb", "intermediate", ["M08-02", "M01-09"], 3.5, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-04", "Activation Functions and Loss Functions", "04_Activation_Functions_and_Loss_Functions.ipynb", "intermediate", ["M08-03"], 2.5, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-05", "Weight Initialization (Xavier/He) and Gradient Pathologies", "05_Weight_Initialization_and_Vanishing_Exploding_Gradients.ipynb", "intermediate", ["M08-04"], 2.5, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-06", "Regularization: Dropout, BatchNorm, and LayerNorm", "06_Regularization_Dropout_BatchNorm_LayerNorm.ipynb", "intermediate", ["M08-05"], 3.0, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-07", "Deep Learning Optimizers and Learning Rate Schedulers", "07_Deep_Learning_Optimizers_and_LR_Schedulers.ipynb", "intermediate", ["M01-13", "M08-05"], 2.5, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-08", "PyTorch Tensors and Autograd", "08_PyTorch_Tensors_and_Autograd.ipynb", "intermediate", ["M08-03"], 2.5, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-09", "PyTorch Dataset, DataLoader, and Custom nn.Module", "09_PyTorch_Dataset_DataLoader_and_nn_Module.ipynb", "intermediate", ["M08-08"], 3.0, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-10", "Training/Validation Loops, Checkpointing, and Early Stopping", "10_Training_Validation_Loops_Checkpointing_EarlyStopping.ipynb", "intermediate", ["M08-09"], 3.0, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-11", "Mixed Precision, GPU Training, and Memory Efficiency", "11_Mixed_Precision_GPU_Training_and_Efficiency.ipynb", "advanced", ["M08-10"], 2.5, False, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "lesson"),
        ("M08-12", "Transfer Learning Fundamentals", "12_Transfer_Learning_Fundamentals.ipynb", "intermediate", ["M08-10"], 2.5, True, ["AI/ML Engineer", "Computer Vision Engineer", "LLM Engineer"], "lesson"),
        ("M08-13", "Mini-Project: NumPy Neural Network Framework and PyTorch Classifier", "13_Mini_Project_NumPy_NN_Framework_and_PyTorch_Classifier.ipynb", "intermediate", ["M08-03", "M08-10"], 4.5, True, ["AI/ML Engineer", "LLM Engineer", "Computer Vision Engineer"], "mini_project"),
    ]
    for row in m08:
        items.append(_entry(row[0], "08_Deep_Learning_and_PyTorch", *row[1:]))

    # Module 09
    m09 = [
        ("M09-01", "Digital Image Representation, Color Spaces, and OpenCV", "01_Digital_Images_Color_Spaces_and_OpenCV.ipynb", "beginner", ["M00-06"], 2.5, True, ["Computer Vision Engineer", "AI/ML Engineer"], "lesson"),
        ("M09-02", "Image Filtering, Edge Detection, and Preprocessing", "02_Image_Filtering_Edge_Detection_and_Preprocessing.ipynb", "intermediate", ["M09-01"], 2.5, True, ["Computer Vision Engineer", "AI/ML Engineer"], "lesson"),
        ("M09-03", "Convolution Operation, Padding, Stride, and Pooling", "03_Convolution_Padding_Stride_and_Pooling.ipynb", "intermediate", ["M09-02", "M08-09"], 3.0, True, ["Computer Vision Engineer", "AI/ML Engineer"], "lesson"),
        ("M09-04", "CNN Forward and Backward Propagation from Scratch", "04_CNN_Forward_and_Backward_Propagation.ipynb", "advanced", ["M09-03", "M08-03"], 3.5, True, ["Computer Vision Engineer", "AI/ML Engineer"], "lesson"),
        ("M09-05", "Classic CNN Architectures: LeNet, AlexNet, and VGG", "05_Classic_CNNs_LeNet_AlexNet_VGG.ipynb", "intermediate", ["M09-03"], 2.5, True, ["Computer Vision Engineer"], "lesson"),
        ("M09-06", "Modern CNNs: ResNet, MobileNet, and EfficientNet", "06_Modern_CNNs_ResNet_MobileNet_EfficientNet.ipynb", "intermediate", ["M09-05"], 3.0, True, ["Computer Vision Engineer", "AI/ML Engineer"], "lesson"),
        ("M09-07", "Data Augmentation and Vision Transfer Learning", "07_Data_Augmentation_and_Vision_Transfer_Learning.ipynb", "intermediate", ["M09-06", "M08-12"], 2.5, True, ["Computer Vision Engineer", "AI/ML Engineer"], "lesson"),
        ("M09-08", "Object Detection: Bounding Boxes, IoU, NMS, R-CNN, and YOLO", "08_Object_Detection_BBox_IoU_NMS_RCNN_YOLO.ipynb", "advanced", ["M09-06"], 3.5, True, ["Computer Vision Engineer"], "lesson"),
        ("M09-09", "Semantic and Instance Segmentation with U-Net", "09_Semantic_and_Instance_Segmentation_UNet.ipynb", "advanced", ["M09-06"], 3.0, False, ["Computer Vision Engineer"], "lesson"),
        ("M09-10", "Vision Transformers (ViT)", "10_Vision_Transformers_ViT.ipynb", "advanced", ["M09-06", "M11-02"], 3.0, False, ["Computer Vision Engineer", "AI/ML Engineer"], "lesson"),
        ("M09-11", "OCR Fundamentals, CTC Loss, and CRNN", "11_OCR_Fundamentals_CTC_Loss_and_CRNN.ipynb", "advanced", ["M09-06", "M10-08"], 3.5, True, ["Computer Vision Engineer", "AI/ML Engineer"], "lesson"),
        ("M09-12", "Document Preprocessing, Layout, Deskewing, and Khmer OCR (CER/WER)", "12_Document_Preprocessing_Layout_and_Khmer_OCR_CER_WER.ipynb", "advanced", ["M09-02", "M09-11"], 3.5, True, ["Computer Vision Engineer", "AI/ML Engineer"], "lesson"),
        ("M09-13", "Mini-Project: Khmer Document Intelligence and OCR Pipeline", "13_Mini_Project_Khmer_Document_Intelligence_OCR.ipynb", "advanced", ["M09-12"], 4.5, True, ["Computer Vision Engineer", "AI/ML Engineer"], "mini_project"),
    ]
    for row in m09:
        items.append(_entry(row[0], "09_Computer_Vision", *row[1:]))

    # Module 10
    m10 = [
        ("M10-01", "Text Preprocessing, Unicode, and Khmer Language Challenges", "01_Text_Preprocessing_Unicode_and_Khmer_Challenges.ipynb", "beginner", ["M00-01"], 2.5, True, ["LLM Engineer", "AI/ML Engineer", "Data Scientist"], "lesson"),
        ("M10-02", "Tokenization, Stemming, and Lemmatization", "02_Tokenization_Stemming_and_Lemmatization.ipynb", "beginner", ["M10-01"], 2.0, True, ["LLM Engineer", "AI/ML Engineer", "Data Scientist"], "lesson"),
        ("M10-03", "Bag of Words, TF-IDF, and N-Grams", "03_Bag_of_Words_TFIDF_and_NGrams.ipynb", "intermediate", ["M10-02", "M03-07"], 2.5, True, ["LLM Engineer", "AI/ML Engineer", "Data Scientist"], "lesson"),
        ("M10-04", "Text Classification and Sentiment Analysis", "04_Text_Classification_and_Sentiment_Analysis.ipynb", "intermediate", ["M10-03", "M04-05"], 2.5, True, ["Data Scientist", "AI/ML Engineer", "LLM Engineer"], "lesson"),
        ("M10-05", "Word Embeddings: Word2Vec, CBOW, and Skip-Gram", "05_Word_Embeddings_Word2Vec_CBOW_SkipGram.ipynb", "intermediate", ["M10-03", "M08-09"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M10-06", "GloVe, FastText, and Semantic Similarity", "06_GloVe_FastText_and_Semantic_Similarity.ipynb", "intermediate", ["M10-05"], 2.5, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M10-07", "Recurrent Neural Networks and Backpropagation Through Time", "07_RNNs_and_Backpropagation_Through_Time.ipynb", "intermediate", ["M08-03", "M10-05"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M10-08", "LSTM, GRU, and Bidirectional Networks", "08_LSTM_GRU_and_Bidirectional_Networks.ipynb", "intermediate", ["M10-07"], 3.0, True, ["LLM Engineer", "AI/ML Engineer", "Computer Vision Engineer"], "lesson"),
        ("M10-09", "Sequence-to-Sequence Models, Encoder-Decoder, and Attention", "09_Seq2Seq_Encoder_Decoder_and_Attention.ipynb", "advanced", ["M10-08"], 3.5, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M10-10", "Named Entity Recognition, Summarization, and Machine Translation", "10_NER_Summarization_and_Machine_Translation.ipynb", "advanced", ["M10-09"], 3.0, False, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M10-11", "Mini-Project: Multilingual Text Classification and Khmer NLP System", "11_Mini_Project_Multilingual_Khmer_NLP_System.ipynb", "intermediate", ["M10-01", "M10-04", "M10-08"], 4.0, True, ["LLM Engineer", "AI/ML Engineer"], "mini_project"),
    ]
    for row in m10:
        items.append(_entry(row[0], "10_Natural_Language_Processing", *row[1:]))

    # Module 11
    m11 = [
        ("M11-01", "Limitations of Recurrent Networks and Transformer Overview", "01_Limitations_of_RNNs_and_Transformer_Overview.ipynb", "intermediate", ["M10-09"], 2.5, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-02", "Scaled Dot-Product and Self-Attention from Scratch", "02_Scaled_Dot_Product_and_Self_Attention_From_Scratch.ipynb", "advanced", ["M11-01", "M01-03"], 3.5, True, ["LLM Engineer", "AI/ML Engineer", "Computer Vision Engineer"], "lesson"),
        ("M11-03", "Multi-Head and Cross-Attention from Scratch", "03_Multi_Head_and_Cross_Attention_From_Scratch.ipynb", "advanced", ["M11-02"], 3.5, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-04", "Positional Encoding and Rotary Positional Embeddings (RoPE)", "04_Positional_Encoding_and_RoPE.ipynb", "advanced", ["M11-02"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-05", "Transformer Block, FFN, Residuals, and LayerNorm from Scratch", "05_Transformer_Block_FFN_Residuals_LayerNorm.ipynb", "advanced", ["M11-03", "M11-04", "M08-06"], 3.5, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-06", "Encoder, Decoder, and Encoder-Decoder Models (BERT, GPT, T5)", "06_Encoder_Decoder_Architectures_BERT_GPT_T5.ipynb", "intermediate", ["M11-05"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-07", "Tokenization Algorithms: BPE and SentencePiece from Scratch", "07_Tokenization_BPE_and_SentencePiece_From_Scratch.ipynb", "intermediate", ["M10-02"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-08", "Language Modeling, Next-Token Prediction, Cross-Entropy & Perplexity", "08_Language_Modeling_CrossEntropy_and_Perplexity.ipynb", "intermediate", ["M11-06", "M11-07"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-09", "Building a Small GPT-Style Language Model from Scratch in PyTorch", "09_Mini_GPT_From_Scratch_in_PyTorch.ipynb", "advanced", ["M11-05", "M11-08"], 4.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-10", "Pretraining, Supervised Fine-Tuning, and Instruction Tuning", "10_Pretraining_SFT_and_Instruction_Tuning.ipynb", "advanced", ["M11-09"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-11", "PEFT, LoRA, QLoRA, and Quantization", "11_PEFT_LoRA_QLoRA_and_Quantization.ipynb", "advanced", ["M11-10"], 3.5, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-12", "RLHF, Direct Preference Optimization, Distillation, and MoE", "12_RLHF_DPO_Distillation_and_Mixture_of_Experts.ipynb", "advanced", ["M11-10"], 3.0, False, ["LLM Engineer"], "lesson"),
        ("M11-13", "Decoding Strategies: Temperature, Top-k, Top-p, and Beam Search", "13_Decoding_Temperature_TopK_TopP_BeamSearch.ipynb", "intermediate", ["M11-08"], 2.5, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-14", "KV Caching, Inference Optimization, Context Limits, Eval & Hallucinations", "14_KV_Cache_Context_Limits_Eval_and_Hallucinations.ipynb", "advanced", ["M11-09", "M11-13"], 3.5, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M11-15", "Mini-Project: Build and Train a Miniature GPT-Style Language Model", "15_Mini_Project_Train_and_Evaluate_Mini_GPT.ipynb", "advanced", ["M11-09", "M11-13"], 4.5, True, ["LLM Engineer", "AI/ML Engineer"], "mini_project"),
    ]
    for row in m11:
        items.append(_entry(row[0], "11_Transformers_and_LLMs", *row[1:]))

    # Module 12
    m12 = [
        ("M12-01", "Autoencoders and Variational Autoencoders (VAE)", "01_Autoencoders_and_Variational_Autoencoders.ipynb", "intermediate", ["M08-09", "M02-11"], 3.0, True, ["AI/ML Engineer", "Computer Vision Engineer", "LLM Engineer"], "lesson"),
        ("M12-02", "Generative Adversarial Networks (GANs)", "02_Generative_Adversarial_Networks.ipynb", "advanced", ["M12-01"], 3.0, False, ["AI/ML Engineer", "Computer Vision Engineer"], "lesson"),
        ("M12-03", "Diffusion Models: Forward, Reverse, and Denoising Objectives", "03_Diffusion_Models_Forward_Reverse_Denoising.ipynb", "advanced", ["M12-01"], 3.5, False, ["AI/ML Engineer", "Computer Vision Engineer"], "lesson"),
        ("M12-04", "Multimodal AI and Vision-Language Models", "04_Multimodal_AI_and_Vision_Language_Models.ipynb", "advanced", ["M11-06", "M09-06"], 3.0, False, ["LLM Engineer", "Computer Vision Engineer", "AI/ML Engineer"], "lesson"),
        ("M12-05", "Embeddings, Cosine Similarity, and ANN Indexing (FAISS/pgvector/Qdrant)", "05_Embeddings_Cosine_Similarity_and_ANN_FAISS_pgvector_Qdrant.ipynb", "intermediate", ["M10-06", "M01-02"], 3.0, True, ["LLM Engineer", "AI/ML Engineer", "Data Engineer"], "lesson"),
        ("M12-06", "Document Ingestion, Chunking, and Metadata Filtering", "06_Document_Ingestion_Chunking_and_Metadata_Filtering.ipynb", "intermediate", ["M12-05"], 2.5, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M12-07", "Sparse (BM25), Dense, Hybrid Search, and Reranking", "07_Sparse_BM25_Dense_Hybrid_Search_and_Reranking.ipynb", "intermediate", ["M12-06"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M12-08", "Query Rewriting, Context Construction, Citations, and RAG Evaluation", "08_Query_Rewriting_Context_Citations_and_RAG_Evaluation.ipynb", "intermediate", ["M12-07"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M12-09", "Prompt Engineering, Structured Outputs, and Function/Tool Calling", "09_Prompt_Engineering_Structured_Outputs_Function_Calling.ipynb", "intermediate", ["M11-13"], 2.5, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M12-10", "Agent Workflows, Planning, Memory, and State Management", "10_Agent_Workflows_Planning_Memory_and_State.ipynb", "intermediate", ["M12-09"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M12-11", "Multi-Agent Systems, Human-in-the-Loop, and MCP Fundamentals", "11_Multi_Agent_HITL_and_MCP_Fundamentals.ipynb", "advanced", ["M12-10"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M12-12", "Agent Observability, Security, Prompt Injection, and Cost Optimization", "12_Agent_Observability_Security_Prompt_Injection_Cost.ipynb", "advanced", ["M12-08", "M12-10"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M12-13", "Mini-Project: Khmer & English Document Assistant (RAG + Citations + Tools)", "13_Mini_Project_Khmer_English_RAG_Agent_Assistant.ipynb", "advanced", ["M12-08", "M12-10"], 4.5, True, ["LLM Engineer", "AI/ML Engineer"], "mini_project"),
    ]
    for row in m12:
        items.append(_entry(row[0], "12_Generative_AI_RAG_and_Agents", *row[1:]))

    # Module 13
    m13 = [
        ("M13-01", "RL Fundamentals: Agents, Environments, States, Actions, Rewards & MDPs", "01_RL_Fundamentals_Agents_Envs_MDPs.ipynb", "intermediate", ["M02-04"], 2.5, True, ["AI/ML Engineer"], "lesson"),
        ("M13-02", "Policies, Value Functions, and Bellman Equations", "02_Policies_Value_Functions_and_Bellman_Equations.ipynb", "intermediate", ["M13-01"], 3.0, True, ["AI/ML Engineer"], "lesson"),
        ("M13-03", "Dynamic Programming: Policy Iteration and Value Iteration", "03_Dynamic_Programming_Policy_and_Value_Iteration.ipynb", "intermediate", ["M13-02"], 3.0, True, ["AI/ML Engineer"], "lesson"),
        ("M13-04", "Multi-Armed Bandits: Exploration vs Exploitation", "04_Multi_Armed_Bandits_Exploration_Exploitation.ipynb", "intermediate", ["M13-01", "M02-05"], 2.5, True, ["AI/ML Engineer", "Data Scientist"], "lesson"),
        ("M13-05", "Monte Carlo Methods for Reinforcement Learning", "05_Monte_Carlo_Methods_for_RL.ipynb", "intermediate", ["M13-03"], 2.5, False, ["AI/ML Engineer"], "lesson"),
        ("M13-06", "Temporal Difference Learning: SARSA and Q-Learning", "06_Temporal_Difference_SARSA_and_QLearning.ipynb", "intermediate", ["M13-03", "M13-04"], 3.0, True, ["AI/ML Engineer"], "lesson"),
        ("M13-07", "Deep Q-Networks (DQN), Experience Replay, and Target Networks", "07_Deep_Q_Networks_Replay_and_Target_Networks.ipynb", "advanced", ["M13-06", "M08-10"], 3.5, True, ["AI/ML Engineer"], "lesson"),
        ("M13-08", "Policy Gradients and REINFORCE", "08_Policy_Gradients_and_REINFORCE.ipynb", "advanced", ["M13-07"], 3.0, True, ["AI/ML Engineer", "LLM Engineer"], "lesson"),
        ("M13-09", "Actor-Critic, PPO Fundamentals, and Reward Design", "09_Actor_Critic_PPO_and_Reward_Design.ipynb", "advanced", ["M13-08"], 3.5, True, ["AI/ML Engineer", "LLM Engineer"], "lesson"),
        ("M13-10", "Mini-Project: Train an RL Agent in a Reproducible Simulated Environment", "10_Mini_Project_Simulated_Environment_RL_Agent.ipynb", "advanced", ["M13-06", "M13-07"], 4.0, True, ["AI/ML Engineer"], "mini_project"),
    ]
    for row in m13:
        items.append(_entry(row[0], "13_Reinforcement_Learning", *row[1:]))

    # Module 14
    m14 = [
        ("M14-01", "Relational Database Design, PostgreSQL, and Advanced SQL", "01_Relational_Databases_PostgreSQL_and_Advanced_SQL.ipynb", "intermediate", ["M03-03"], 3.0, True, ["Data Engineer", "AI/ML Engineer"], "lesson"),
        ("M14-02", "ETL, ELT, Batch Processing, and Streaming Concepts", "02_ETL_ELT_Batch_and_Streaming_Concepts.ipynb", "intermediate", ["M14-01"], 2.5, True, ["Data Engineer", "AI/ML Engineer"], "lesson"),
        ("M14-03", "Apache Spark Architecture, PySpark DataFrames, and Spark SQL", "03_Apache_Spark_PySpark_DataFrames_and_SparkSQL.ipynb", "intermediate", ["M14-02"], 3.5, True, ["Data Engineer", "Data Scientist"], "lesson"),
        ("M14-04", "Distributed Processing: Partitioning, Joins, Shuffles, and Parquet", "04_Partitioning_Joins_Shuffles_and_Parquet.ipynb", "advanced", ["M14-03"], 3.0, True, ["Data Engineer"], "lesson"),
        ("M14-05", "Data Warehouses, Lakes, Lakehouses, Airflow, and Data Quality Testing", "05_Data_Warehouses_Lakes_Lakehouses_Airflow_Quality.ipynb", "intermediate", ["M14-02"], 3.0, True, ["Data Engineer"], "lesson"),
        ("M14-06", "ML System Design and Experiment Tracking with MLflow", "06_ML_System_Design_and_Experiment_Tracking_MLflow.ipynb", "intermediate", ["M06-05", "M06-09"], 3.0, True, ["AI/ML Engineer", "Data Scientist", "LLM Engineer"], "lesson"),
        ("M14-07", "Dataset/Model Versioning, Model Registry, and Serialization", "07_Data_Model_Versioning_Registry_Serialization.ipynb", "intermediate", ["M14-06"], 2.5, True, ["AI/ML Engineer", "Data Engineer"], "lesson"),
        ("M14-08", "FastAPI, REST API Design, Batch and Real-Time Model Serving", "08_FastAPI_REST_APIs_Batch_and_Realtime_Serving.ipynb", "intermediate", ["M14-07"], 3.0, True, ["AI/ML Engineer", "LLM Engineer", "Data Engineer"], "lesson"),
        ("M14-09", "Docker, Docker Compose, CI/CD, and Automated Testing", "09_Docker_Docker_Compose_CICD_and_Automated_Testing.ipynb", "intermediate", ["M14-08"], 3.0, True, ["AI/ML Engineer", "Data Engineer", "LLM Engineer"], "lesson"),
        ("M14-10", "Model Monitoring, Data/Concept Drift, and Retraining Strategies", "10_Monitoring_Data_Concept_Drift_and_Retraining.ipynb", "intermediate", ["M14-08"], 3.0, True, ["AI/ML Engineer", "Data Scientist"], "lesson"),
        ("M14-11", "Feature Stores, Logging, and Observability", "11_Feature_Stores_Logging_and_Observability.ipynb", "advanced", ["M14-05", "M14-10"], 2.5, False, ["AI/ML Engineer", "Data Engineer"], "lesson"),
        ("M14-12", "LLMOps, Model Security, Privacy, and Responsible AI", "12_LLMOps_Model_Security_Privacy_Responsible_AI.ipynb", "advanced", ["M12-12", "M14-10"], 3.0, True, ["LLM Engineer", "AI/ML Engineer"], "lesson"),
        ("M14-13", "Cloud Deployment, Kubernetes Fundamentals, Performance & Cost Management", "13_Cloud_Kubernetes_Performance_and_Cost_Management.ipynb", "advanced", ["M14-09"], 3.0, False, ["AI/ML Engineer", "Data Engineer"], "lesson"),
        ("M14-14", "Mini-Project: Deploy and Monitor an End-to-End ML System", "14_Mini_Project_Deploy_and_Monitor_ML_System.ipynb", "advanced", ["M14-08", "M14-09", "M14-10"], 4.5, True, ["AI/ML Engineer", "Data Engineer"], "mini_project"),
    ]
    for row in m14:
        items.append(_entry(row[0], "14_Data_Engineering_and_MLOps", *row[1:]))

    # Module 15: 6 Capstones (2 notebooks each = 12 notebooks)
    capstones = [
        ("M15-01", "Capstone 01A: Financial Forecasting Data, Baselines & Modeling", "Capstone_01_Financial_Forecasting_Platform/01_Data_Modeling_and_Experiments.ipynb", ["M07-13"], ["Financial Data Scientist", "Data Scientist"]),
        ("M15-02", "Capstone 01B: Risk Scenarios, Dashboard & FastAPI Service", "Capstone_01_Financial_Forecasting_Platform/02_Evaluation_Deployment_and_Analysis.ipynb", ["M15-01", "M14-08"], ["Financial Data Scientist", "Data Scientist"]),
        ("M15-03", "Capstone 02A: Credit Risk & Fraud Feature Engineering and Models", "Capstone_02_Banking_Credit_Risk_and_Fraud/01_Data_Modeling_and_Experiments.ipynb", ["M04-18", "M06-11"], ["Financial Data Scientist", "Data Scientist", "AI/ML Engineer"]),
        ("M15-04", "Capstone 02B: Calibration, SHAP, Fairness & Business Cost Analysis", "Capstone_02_Banking_Credit_Risk_and_Fraud/02_Evaluation_Deployment_and_Analysis.ipynb", ["M15-03"], ["Financial Data Scientist", "Data Scientist", "AI/ML Engineer"]),
        ("M15-05", "Capstone 03A: Khmer Document Preprocessing, Detection & OCR", "Capstone_03_Khmer_Document_Intelligence/01_Data_Modeling_and_Experiments.ipynb", ["M09-13"], ["Computer Vision Engineer", "AI/ML Engineer"]),
        ("M15-06", "Capstone 03B: Layout Extraction, CER/WER Evaluation & Structured JSON", "Capstone_03_Khmer_Document_Intelligence/02_Evaluation_Deployment_and_Analysis.ipynb", ["M15-05"], ["Computer Vision Engineer", "AI/ML Engineer"]),
        ("M15-07", "Capstone 04A: Mini-GPT Tokenizer, Architecture & Training Loop", "Capstone_04_GPT_Language_Model_From_Scratch/01_Data_Modeling_and_Experiments.ipynb", ["M11-15"], ["LLM Engineer", "AI/ML Engineer"]),
        ("M15-08", "Capstone 04B: Mini-GPT Checkpointing, Perplexity Eval & Generation", "Capstone_04_GPT_Language_Model_From_Scratch/02_Evaluation_Deployment_and_Analysis.ipynb", ["M15-07"], ["LLM Engineer", "AI/ML Engineer"]),
        ("M15-09", "Capstone 05A: Hybrid RAG Pipeline, Reranking & Citations", "Capstone_05_Production_RAG_and_AI_Agent/01_Data_Modeling_and_Experiments.ipynb", ["M12-13"], ["LLM Engineer", "AI/ML Engineer"]),
        ("M15-10", "Capstone 05B: Tool-Calling Agent, Security Guardrails, Eval & FastAPI", "Capstone_05_Production_RAG_and_AI_Agent/02_Evaluation_Deployment_and_Analysis.ipynb", ["M15-09", "M14-08"], ["LLM Engineer", "AI/ML Engineer"]),
        ("M15-11", "Capstone 06A: End-to-End Pipeline, Data Validation & Model Registry", "Capstone_06_End_to_End_Production_AI_Platform/01_Data_Modeling_and_Experiments.ipynb", ["M14-14"], ["AI/ML Engineer", "Data Engineer"]),
        ("M15-12", "Capstone 06B: Serving, Drift Monitoring, CI/CD & Dashboard", "Capstone_06_End_to_End_Production_AI_Platform/02_Evaluation_Deployment_and_Analysis.ipynb", ["M15-11"], ["AI/ML Engineer", "Data Engineer"]),
    ]
    for nb_id, title, rel_path, prereqs, tracks in capstones:
        items.append(_entry(nb_id, "15_Capstone_Projects", title, rel_path, "advanced", prereqs, 6.0, True, tracks, "capstone"))

    return items


def main() -> None:
    curriculum = build_curriculum()
    # Preserve existing statuses if manifest already exists
    if MANIFEST_PATH.exists():
        existing = {
            e["notebook_id"]: e
            for e in json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("notebooks", [])
        }
        for entry in curriculum:
            prev = existing.get(entry["notebook_id"])
            if prev:
                entry["implementation_status"] = prev.get("implementation_status", "pending")
                entry["execution_status"] = prev.get("execution_status", "not_run")

    payload = {
        "course_name": "AI Engineering: Zero to Advanced",
        "version": "1.0.0",
        "total_notebooks": len(curriculum),
        "total_hours": round(sum(e["estimated_hours"] for e in curriculum), 1),
        "notebooks": curriculum,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(curriculum)} notebooks ({payload['total_hours']} hours) to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
