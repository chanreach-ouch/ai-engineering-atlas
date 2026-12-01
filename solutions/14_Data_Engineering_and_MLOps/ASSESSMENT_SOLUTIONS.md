# Module 14 Assessment Solutions

## Part A
1. **3NF OLTP vs Star Schema OLAP**: 3NF eliminates write anomalies (`UPDATE` once per entity) for fast transactional inserts/updates; OLAP workloads aggregate millions of rows across a few attributes (`sum(amount) GROUP BY country, month`). Star schemas organize measurable events (`fact_transactions`) surrounded by denormalized descriptive tables (`dim_customer`, `dim_date`), minimizing multi-way join hops and maximizing columnar scan speed.
2. **Broadcast Hash Join**: Standard Sort-Merge/Hash Join hashes *both* tables by join key across the network (**all-to-all shuffle**). Broadcasting sends one copy of the small 50MB table to every executor in memory so the huge 500M-row fact partitions never cross the network!
3. **Training-Serving Skew & Feature Stores**: Re-implementing feature logic separately in SQL/Spark for batch training vs Python/FastAPI for live inference introduces subtle edge-case differences (null fills, window boundaries). Feature stores compute from **one canonical feature definition** logged to both an offline parquet/warehouse table (supporting **AS-OF point-in-time joins** so future transactions never leak into training snapshots) and a low-latency key-value online store (Redis/DynamoDB).
4. **Data Drift vs Concept Drift**: Data drift alters marginal input distribution $P(X)$ (e.g., inflation shifts loan sizes higher) while conditional risk $P(Y|X)$ stays valid; Concept drift shifts $P(Y|X)$ itself (same borrower profile suddenly defaults more during a recession). Monitoring input $X$ alone never detects pure Concept Drift—teams must monitor delayed ground-truth labels (`Brier/AUC/Calibration`) or proxy business metrics!

## Part B
5. **PSI Calculation**:
   $$\text{PSI} = \sum_{i=1}^4 (p_i - q_i)\ln\frac{p_i}{q_i}$$
   - Bin 1: $(0.40 - 0.25)\ln(1.6) = 0.15 \times 0.4700 = 0.0705$
   - Bin 2: $(0.30 - 0.25)\ln(1.2) = 0.05 \times 0.1823 = 0.0091$
   - Bin 3: $(0.20 - 0.25)\ln(0.8) = (-0.05)(-0.2231) = 0.0112$
   - Bin 4: $(0.10 - 0.25)\ln(0.4) = (-0.15)(-0.9163) = 0.1374$
   - **Total PSI** $= 0.2282$. Since $0.10 < 0.2282 < 0.25$, it triggers a **Moderate Shift Warning** (investigate feature & monitor closely; $\ge 0.25$ triggers critical retraining!).
6. **Replica Sizing**: Effective capacity per pod at $70\%$ cap $= 25 \times 0.70 = 17.5$ req/s. Needed replicas $= \lceil 180 / 17.5 \rceil = 11$, plus `+1` HA redundancy $\implies 12$ replicas minimum.

## Part C
7. Use `INSERT ... ON CONFLICT DO UPDATE` (or deterministic staging delete+insert inside one ACID transaction) so reruns are idempotent, route schema failures into `dlq_errors`, and run `ks_2samp` + `psi_score` assertions in CI/cron checks.
8. Python `pickle` executes arbitrary `__reduce__` opcodes during deserialization (**Remote Code Execution** on tampered files). Safer practices: store numeric weights via **`safetensors` / ONNX / JSON-parameterized schemas** and verify cryptographic **SHA-256 checksums** against signed model registry metadata before loading!
