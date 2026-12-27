# Benchmark Report — Cost-Aware Multi-LLM Router

- **Classifier Mode:** `offline-local-fallback`
- **Golden Dataset Size:** `100` labeled queries
- **Baseline Model:** `z-ai/glm-5.3:free`

## 1. Classification Accuracy & Latency

| Metric | Value |
| :--- | :--- |
| Complexity Accuracy | **84.0%** |
| Task Type Accuracy | **82.0%** |
| Latency Mean | `0.021 ms` |
| Latency p50 | `0.019 ms` |
| Latency p95 | `0.029 ms` |

### Per-Class Complexity Metrics

| Complexity | Precision | Recall | F1 | Support |
| :--- | :--- | :--- | :--- | :--- |
| `easy` | 0.882 | 0.882 | 0.882 | 34 |
| `medium` | 0.743 | 0.788 | 0.765 | 33 |
| `hard` | 0.903 | 0.848 | 0.875 | 33 |

### Confusion Matrix (Rows = Expected, Cols = Predicted)

| Expected \ Predicted | `easy` | `medium` | `hard` |
| :--- | :--- | :--- | :--- |
| `easy` | 30 | 4 | 0 |
| `medium` | 4 | 26 | 3 |
| `hard` | 0 | 5 | 28 |

## 2. Routing Strategy Comparison

| Strategy | Total Cost (USD) | Savings vs Baseline | Avg Quality | Avg Latency | Tiers |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `always_premium_baseline` | `$0.354840` | `0.00%` | `0.940` | `1100.0 ms` | premium:100 |
| `cost_optimized` | `$0.221328` | `37.63%` | `0.854` | `781.3 ms` | balanced:35, cheap:34, premium:31 |
| `balanced` | `$0.221328` | `37.63%` | `0.854` | `781.3 ms` | balanced:35, cheap:34, premium:31 |
| `quality_first` | `$0.221328` | `37.63%` | `0.854` | `781.3 ms` | balanced:35, cheap:34, premium:31 |
| `latency_first` | `$0.221328` | `37.63%` | `0.854` | `781.3 ms` | balanced:35, cheap:34, premium:31 |

## 3. Routing Quality & Risk Analysis

| Outcome | Count | Meaning |
| :--- | :--- | :--- |
| Exact tier match | **84** | Optimal cost/quality match |
| Under-routed | **9** | Quality risk (routed cheaper than label) |
| Severe under-routed (`hard`→`easy`) | **0** | High quality risk |
| Over-routed | **7** | Cost waste (routed pricier than label) |

## 4. Sample Misclassified Queries (Top 10)

| ID | Expected | Predicted | Confidence | Query |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `easy/qa` | `easy/coding` | 0.84 | What is the capital of France? |
| 9 | `easy/classification` | `medium/classification` | 0.66 | Classify the sentiment of: 'I love this app!' |
| 10 | `easy/classification` | `medium/classification` | 0.66 | Classify this email as spam or not: 'Win a free iPhone now!' |
| 23 | `easy/classification` | `medium/classification` | 0.66 | Classify this review: 'The battery died in two hours.' |
| 24 | `easy/classification` | `medium/classification` | 0.66 | Categorize this news headline: 'Stocks rally after rate cut.' |
| 31 | `easy/math` | `easy/qa` | 0.84 | What is the square root of 64? |
| 36 | `medium/summarization` | `hard/summarization` | 0.76 | Summarize the key takeaways of event-driven microservices architecture in five b |
| 38 | `medium/reasoning` | `medium/coding` | 0.71 | Compare relational SQL databases and NoSQL document stores with pros and cons. |
| 40 | `medium/math` | `easy/math` | 0.72 | Calculate the probability of rolling two sixes on two fair six-sided dice. |
| 43 | `medium/summarization` | `medium/coding` | 0.76 | Summarize the main differences between REST APIs and GraphQL for mobile clients. |
