# Module 14 — Data Engineering and MLOps

## Module Overview
Production AI systems fail far more often from broken data pipelines, schema drift, training-serving skew, unpinned artifacts, and silent data drift than from model architecture choices. This module equips you with end-to-end **Data Engineering** (normalized SQL schemas, window functions, ETL/ELT, PySpark/distributed shuffles, Parquet partitioning, DAG orchestration, data contracts) and **MLOps / LLMOps** (experiment tracking, model registry & serialization, FastAPI REST inference, Docker/CI-CD, PSI/KS drift detection, point-in-time feature stores, LLMOps & Responsible AI, and cloud/Kubernetes unit economics).

## Learning Objectives
1. Design 3NF/Star schemas, write advanced SQL CTEs/window aggregations (`ROW_NUMBER`, `LAG`, `SUM OVER`), and build idempotent ETL/ELT pipelines with dead-letter queues.
2. Explain Spark Catalyst query planning, shuffle costs, broadcast joins, and columnar Parquet compression/partition pruning (runnable locally in pure Python/SQLite/NumPy with optional `pyspark` & `pyarrow` hooks).
3. Implement lightweight experiment trackers, content-hashed model registries, safe Pydantic-validated **FastAPI** inference services, **PSI/KS drift monitors**, point-in-time **Feature Store** lookups, and Responsible AI subgroup audits.
4. Ship an end-to-end credit-risk **Deploy & Monitor ML System** mini-project.

## Prerequisites
- [Module 03 — Data Science and Preprocessing](../03_Data_Science_and_Preprocessing/README.md)
- [Module 06 — Applied Machine Learning](../06_Applied_Machine_Learning/README.md)

## Recommended Study Order
1. `01_Relational_Databases_PostgreSQL_and_Advanced_SQL.ipynb`
2. `02_ETL_ELT_Batch_and_Streaming_Concepts.ipynb`
3. `03_Apache_Spark_PySpark_DataFrames_and_SparkSQL.ipynb`
4. `04_Partitioning_Joins_Shuffles_and_Parquet.ipynb`
5. `05_Data_Warehouses_Lakes_Lakehouses_Airflow_Quality.ipynb`
6. `06_ML_System_Design_and_Experiment_Tracking_MLflow.ipynb`
7. `07_Data_Model_Versioning_Registry_Serialization.ipynb`
8. `08_FastAPI_REST_APIs_Batch_and_Realtime_Serving.ipynb`
9. `09_Docker_Docker_Compose_CICD_and_Automated_Testing.ipynb`
10. `10_Monitoring_Data_Concept_Drift_and_Retraining.ipynb`
11. `11_Feature_Stores_Logging_and_Observability.ipynb`
12. `12_LLMOps_Model_Security_Privacy_Responsible_AI.ipynb`
13. `13_Cloud_Kubernetes_Performance_and_Cost_Management.ipynb`
14. `14_Mini_Project_Deploy_and_Monitor_ML_System.ipynb`

## Module Completion Checklist
- [ ] Completed all 13 lessons and exercises (verified against [EXERCISE_SOLUTIONS.md](../solutions/14_Data_Engineering_and_MLOps/EXERCISE_SOLUTIONS.md)).
- [ ] Built [14_Mini_Project_Deploy_and_Monitor_ML_System.ipynb](14_Mini_Project_Deploy_and_Monitor_ML_System.ipynb).
- [ ] Passed [ASSESSMENT.md](ASSESSMENT.md) and checked [ASSESSMENT_SOLUTIONS.md](../solutions/14_Data_Engineering_and_MLOps/ASSESSMENT_SOLUTIONS.md).

## References
- Kleppmann (2017), *Designing Data-Intensive Applications*.
- Huyen (2022), *Designing Machine Learning Systems*.
- Sculley et al. (2015), *Hidden Technical Debt in Machine Learning Systems*.
