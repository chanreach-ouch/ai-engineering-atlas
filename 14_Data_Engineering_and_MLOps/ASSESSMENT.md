# Module 14 Assessment — Data Engineering and MLOps

**Passing target**: $\ge 80\%$ across Data Architecture, SQL/Distributed Processing, and MLOps Reliability. Reference solutions are in `../solutions/14_Data_Engineering_and_MLOps/ASSESSMENT_SOLUTIONS.md`.

## Part A — Conceptual & Architecture (40 pts)
1. Contrast **3NF OLTP schemas** vs **Star Schema OLAP data marts**, explaining why analytics pipelines denormalize dimensions into fact-table joins.
2. Explain why **broadcast hash joins** eliminate expensive network shuffles in Apache Spark when joining a 500M-row fact table against a 50MB lookup table.
3. What causes **training-serving skew**, and how does an **offline + online Feature Store** with **point-in-time joins (`AS OF`)** eliminate both training leakage and online skew?
4. Compare **Data Drift** ($P(X)$ changes) vs **Concept Drift** ($P(Y|X)$ changes) and explain why monitoring only prediction histograms misses sudden Concept Drift!

## Part B — Mathematical & Quantitative Diagnostics (30 pts)
5. Given baseline feature bin fractions $q = [0.25, 0.25, 0.25, 0.25]$ and current production fractions $p = [0.40, 0.30, 0.20, 0.10]$, compute the **Population Stability Index (PSI)** and state whether standard thresholds (`0.1`, `0.25`) trigger a warning or critical drift alert.
6. A FastAPI model pod runs 1 worker handling 25 req/sec at 100% CPU utilization, serving peak load of 180 req/sec with `N+1` high-availability redundancy and target 70% utilization cap. Compute minimum required replicas.

## Part C — Practical Engineering (30 pts)
7. Write an **idempotent SQL/Python upsert + dead-letter quarantine** function and an automated **PSI + KS drift test** asserting threshold alerts cleanly.
8. Explain why arbitrary `pickle.loads()` of untrusted artifacts is a critical security vulnerability and name two safer artifact/weights serialization practices.
