# Benchmark Report — Cost-Aware Multi-LLM Router

- **Classifier Mode:** `live`
- **Golden Dataset Size:** `100` labeled queries
- **Baseline Model:** `z-ai/glm-5.3:free`

## 1. Classification Accuracy & Latency

| Metric | Value |
| :--- | :--- |
| Complexity Accuracy | **99.0%** |
| Task Type Accuracy | **88.0%** |
| Latency Mean | `855.195 ms` |
| Latency p50 | `691.826 ms` |
| Latency p95 | `1918.571 ms` |

### Per-Class Complexity Metrics

| Complexity | Precision | Recall | F1 | Support |
| :--- | :--- | :--- | :--- | :--- |
| `easy` | 0.971 | 1.000 | 0.986 | 34 |
| `medium` | 1.000 | 0.970 | 0.985 | 33 |
| `hard` | 1.000 | 1.000 | 1.000 | 33 |

### Confusion Matrix (Rows = Expected, Cols = Predicted)

| Expected \ Predicted | `easy` | `medium` | `hard` |
| :--- | :--- | :--- | :--- |
| `easy` | 34 | 0 | 0 |
| `medium` | 1 | 32 | 0 |
| `hard` | 0 | 0 | 33 |

## 2. Routing Strategy Comparison

| Strategy | Total Cost (USD) | Savings vs Baseline | Avg Quality | Avg Latency | Tiers |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `always_premium_baseline` | `$0.354840` | `0.00%` | `0.940` | `1100.0 ms` | premium:100 |
| `cost_optimized` | `$0.246408` | `30.56%` | `0.857` | `789.5 ms` | balanced:29, cheap:35, premium:36 |
| `balanced` | `$0.246408` | `30.56%` | `0.857` | `789.5 ms` | balanced:29, cheap:35, premium:36 |
| `quality_first` | `$0.246408` | `30.56%` | `0.857` | `789.5 ms` | balanced:29, cheap:35, premium:36 |
| `latency_first` | `$0.246408` | `30.56%` | `0.857` | `789.5 ms` | balanced:29, cheap:35, premium:36 |

## 3. Routing Quality & Risk Analysis

| Outcome | Count | Meaning |
| :--- | :--- | :--- |
| Exact tier match | **99** | Optimal cost/quality match |
| Under-routed | **1** | Quality risk (routed cheaper than label) |
| Severe under-routed (`hard`→`easy`) | **0** | High quality risk |
| Over-routed | **0** | Cost waste (routed pricier than label) |

## 4. Sample Misclassified Queries (Top 10)

| ID | Expected | Predicted | Confidence | Query |
| :--- | :--- | :--- | :--- | :--- |
| 35 | `medium/qa` | `medium/reasoning` | 0.76 | Explain how Redis caching reduces backend database load with a short example. |
| 40 | `medium/math` | `easy/math` | 0.89 | Calculate the probability of rolling two sixes on two fair six-sided dice. |
| 42 | `medium/qa` | `medium/reasoning` | 0.84 | Explain the difference between synchronous and asynchronous I/O in web servers. |
| 43 | `medium/summarization` | `medium/reasoning` | 0.88 | Summarize the main differences between REST APIs and GraphQL for mobile clients. |
| 45 | `medium/qa` | `medium/reasoning` | 0.56 | Describe how Docker multi-stage builds reduce final container image sizes. |
| 50 | `medium/qa` | `medium/reasoning` | 0.69 | Explain how HTTP keep-alive connections improve throughput and reduce latency. |
| 54 | `medium/summarization` | `medium/coding` | 0.79 | Write a brief overview of how garbage collection works in Python. |
| 55 | `medium/qa` | `medium/reasoning` | 0.74 | Explain the difference between a process and a thread in modern operating system |
| 60 | `medium/qa` | `medium/reasoning` | 0.74 | Explain how indexing speeds up SELECT queries in PostgreSQL and slows down write |
| 65 | `medium/qa` | `medium/reasoning` | 0.55 | Explain what a circuit breaker pattern does when a downstream API starts timing  |
