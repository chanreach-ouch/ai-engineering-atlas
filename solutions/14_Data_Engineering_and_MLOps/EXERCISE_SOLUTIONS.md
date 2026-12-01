# Module 14 Exercise Solutions — Data Engineering and MLOps

> Reference solutions for Beginner, Intermediate, and Advanced exercises across Lessons 01–13 in `14_Data_Engineering_and_MLOps/`.

---

## Lesson 01 — Relational Database Design, PostgreSQL, and Advanced SQL
1. **3-Month Rolling Average Window Query**:
   `AVG(revenue) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)` computes a backward-looking moving mean without joining rows manually.
2. **Idempotent `UPSERT` (`ON CONFLICT DO UPDATE`)**: Re-running the same customer transaction ID updates existing attributes deterministically without duplicate-row explosion or unique-key crashes.
3. **Top-N Per Group (`DENSE_RANK` vs `ROW_NUMBER`)**: Wrap `ROW_NUMBER() OVER (PARTITION BY region ORDER BY amount DESC) AS rn` in a CTE and filter `WHERE rn <= 2`.

---

## Lesson 02 — ETL, ELT, Batch Processing, and Streaming Concepts
1. **Dead-Letter Quarantine Filter**: Partition incoming records by Pydantic/type schema validity (`valid_rows`, `dlq_rows` with `error_reason`) so one malformed record never crashes the entire daily batch.
2. **Watermark Lateness Drop/Side-Output**: Keep tumbling event-time window $W$ open until $\text{max\_event\_time} - \text{allowed\_lateness}$ crosses window end; route events later than watermark to a late-reconciliation audit table.
3. **Idempotent Partition Rewrite**: Delete/overwrite only `WHERE biz_date = '2026-11-01'` inside a single transaction before inserting that day's clean rows.

---

## Lesson 03 — Apache Spark Architecture, PySpark DataFrames, and Spark SQL
1. **Lazy Evaluation Execution Check**: Stacking `.filter()` and `.withColumn()` builds a logical DAG instantaneously without reading rows until an **action** (`.count()`, `.collect()`, `.write`) executes!
2. **Predicate Pushdown Verification**: Filtering immediately after scan lets Parquet skip entire row groups whose min/max statistics fall outside the filter range (`0` rows decoded from skipped groups).
3. **Local Parity Benchmark**: Compare pure SQLite/Pandas group aggregation against optional `pyspark` DataFrame `.groupBy().agg()` confirming exact row-count & sum parity.

---

## Lesson 04 — Partitioning, Joins, Shuffles, and Parquet
1. **Skewed-Key Salting**: Append random salt `0..S-1` to hot keys (`key_salt = concat(key, '_', rand()%8)`) on the large fact table and replicate the small lookup table $S$ times (`explode(array(0..7))`), spreading skewed partition compute evenly across executors!
2. **Parquet Size & Read Speed vs CSV**: Columnar RLE + Dictionary encoding + float packing cuts file size ~3–6x and makes 2-column projections read only those column chunks.
3. **Broadcast vs Shuffle Threshold**: Broadcast when small dimension table fits comfortably in executor memory (`<= 10–100 MB`); above that threshold, fall back to Sort-Merge Join so drivers never OOM.

---

## Lesson 05 — Data Warehouses, Lakes, Lakehouses, Airflow, Quality
1. **Topological DAG Scheduling**: Use Kahn's algorithm (`in_degree == 0` queue) over Airflow-style `upstream -> downstream` dependencies to detect illegal cycles before runtime.
2. **Data Contract Assertions**: Assert `non_null_pct == 1.0`, `min_val <= col <= max_val`, and `unique_pk_ratio == 1.0` between Bronze and Silver promotion; halt downstream Silver->Gold DAG tasks on failure.
3. **Time-Travel Delta Log Replay**: Keep append-only version JSON commits (`v0.json`, `v1.json`) listing active Parquet files; reading version `v0` reconstructs the exact pre-corruption snapshot cleanly!

---

## Lesson 06 — ML System Design and Experiment Tracking
1. **Run Registry Query**: Filter `runs.jsonl` by minimum `val_roc_auc` or `param.C` and sort descending to promote only reproducible winners (`seed`, `git_sha`, `dataset_hash`).
2. **Silent Failure Cost Metric**: Incorporate false-negative credit loss vs false-positive manual review cost into expected profit per decision rather than raw accuracy!
3. **Shadow Deployment Parity**: Run candidate model asynchronously alongside champion without returning candidate decisions to users; log agreement rate & latency percentiles first.

---

## Lesson 07 — Dataset/Model Versioning, Registry, Serialization
1. **SHA-256 Content Integrity Check**: Hash serialized bytes (`hashlib.sha256(data).hexdigest()`), store digest in `registry.json`, and refuse loading whenever runtime digest mismatches stored SHA-256!
2. **JSON Pure-Weight Export vs Pickle**: Export LogisticRegression `coef_` and `intercept_` cleanly into JSON (`model_weights.json`) eliminating arbitrary code-execution risks completely.
3. **Stage Promotion State Machine**: Enforce `DEV -> STAGING -> PROD -> ARCHIVED` transitions with automated validation gate checks before promoting to `PROD`.

---

## Lesson 08 — FastAPI, REST APIs, Batch and Real-Time Serving
1. **Pydantic Request Guardrails**: Reject negative incomes or invalid debt-to-income ratios (`HTTP 422 Unprocessable Entity`) declaratively via `Field(gt=0)` on `CreditRequest`.
2. **Batch Vectorized Inference Endpoint**: Accept `list[CreditRequest]`, convert once into a 2D NumPy matrix `X`, and run one vectorized `predict_proba(X)` call (cutting per-row overhead by 10–30x!).
3. **Latency SLA Test (`TestClient`)**: Measure 100 `/predict` requests in `pytest` verifying `status_code == 200` and p95 latency $< 15\text{ ms}$.

---

## Lesson 09 — Docker, Docker Compose, CI/CD, Automated Testing
1. **Multi-Stage Slim Dockerfile**: Install wheels in `builder` stage and copy only `site-packages` + `src/` into `python:3.12-slim` non-root `USER appuser` image, shrinking image size ~50–70%.
2. **Pre-Release Model Regression Gate**: Run `pytest` checking minimum ROC-AUC $\ge 0.80$, monotonic monotonicity sanity (`higher income -> lower risk` ceteris paribus), and schema validation before building containers.
3. **Zero-Downtime Readiness Probe**: Expose `/health/live` (process alive) separately from `/health/ready` (model weights + SHA-256 loaded and warm!).

---

## Lesson 10 — Monitoring, Data/Concept Drift, Retraining Strategies
1. **PSI Implementation**: Add `max(p_i, 1e-6)` epsilon clipping before `np.log(p_i / q_i)` so empty bins never produce `inf`/`NaN`.
2. **Label-Delayed Concept Drift Simulation**: Shift decision boundary $Y = \mathbb{I}[z + \text{shift} > 0]$ while keeping $P(X)$ stationary; verify PSI stays $<0.05$ while rolling calibration Brier/AUC drops, proving why label feedback cannot be ignored!
3. **Cooldown & Hysteresis Retraining Trigger**: Require 2 consecutive drift windows exceeding `PSI > 0.25` before triggering automated retraining to avoid flapping on single-day anomalies.

---

## Lesson 11 — Feature Stores, Logging, Observability
1. **Point-in-Time AS-OF Join**: For each `(entity_id, label_timestamp)`, match only the latest feature row satisfying `feature_timestamp <= label_timestamp` (`pd.merge_asof`).
2. **Training-Serving Skew Detector**: Compare online-lookup vector values logged at inference against batch-recomputed offline values for the same `(entity_id, timestamp)` and alert whenever $|\Delta| > 10^{-5}$.
3. **Structured JSON Inference Logs**: Log `{request_id, model_version, latency_ms, input_hash, prediction}` in single-line JSON for painless aggregation.

---

## Lesson 12 — LLMOps, Model Security, Privacy, Responsible AI
1. **Subgroup Fairness Audit**: Compute Selection Rate ($\hat{Y}=1$) and True Positive Rate per group (`region` / `age_bucket`) and check **Demographic Parity Ratio** ($\ge 0.80$) and **Equal Opportunity Diff**.
2. **PII Redaction Middleware**: Strip emails, phone numbers, and card digits before writing inference prompts/responses to observability storage.
3. **Canary Rollout + Auto-Rollback**: Route `5%` traffic to prompt/model `v2`, monitor invalid-JSON rate and latency; abort rollback to `v1` immediately if error rate exceeds `1%`.

---

## Lesson 13 — Cloud Deployment, Kubernetes, Performance & Cost
1. **HPA Pod Scaling Formula**: `desired = ceil(current_replicas * (current_metric / target_metric))` bounded between `[minReplicas, maxReplicas]`.
2. **Throughput vs Batching Tradeoff**: Dynamic micro-batching (`max_wait=10ms, max_batch=32`) increases GPU throughput 4–10x while capping worst-case tail latency!
3. **Spot vs On-Demand Architecture**: Run stateless batch training/re-indexing jobs on preemptible/spot nodes with periodic checkpoints, keeping low-latency online inference pods on reserved/on-demand capacity.
