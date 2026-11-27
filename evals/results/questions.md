# Agent eval: business questions

Model `opus`, 30 questions.

| Metric | Value |
|---|---|
| Accuracy | 100.0% (30/30) |
| Accuracy by kind | label 100.0%, number 100.0% |
| Average tool calls | 2.6 |
| Answers that used get_metric | 76.7% |
| Rejected SQL queries | 0 |
| Latency p50 / p95 | 9.0 s / 11.7 s |
| Errors | 0 |

| id | kind | truth | answer | correct | tool calls | latency |
|---|---|---|---|---|---|---|
| mrr-2025-06 | number | 227258 | 227258 | yes | list_metrics, get_metric | 9.8 s |
| active-2024-12 | number | 609 | 609 | yes | list_metrics, get_metric | 8.5 s |
| new-2025-03 | number | 60 | 60 | yes | list_metrics, get_metric | 8.5 s |
| churn-rate-2025-07 | number | 0.043237 | 0.043237 | yes | list_metrics, get_metric | 9.0 s |
| smb-churn-2025-06 | number | 0.074227 | 0.07422680412 | yes | list_metrics, get_metric | 9.2 s |
| top-country-mrr-2025 | label | DE | DE | yes | list_metrics, get_metric | 8.9 s |
| top-channel-new-2024 | label | organic | organic | yes | list_metrics, get_metric | 10.3 s |
| arpa-2025-12 | number | 281.0915 | 281.09 | yes | list_metrics, get_metric | 8.3 s |
| de-enterprise-mrr-2025 | number | 87008 | 87008 | yes | list_metrics, describe_table, describe_table, run_sql, get_metric, run_sql, run_sql | 20.9 s |
| mrr-growth-2025 | number | 204065 | 204065 | yes | list_metrics, get_metric | 9.6 s |
| enterprise-plan-customers-2025 | number | 205 | 205 | yes | list_metrics, get_metric | 8.3 s |
| median-resolution-q3-2025 | number | 52.6256 | 52.63 | yes | list_metrics, describe_table, run_sql, get_metric | 11.7 s |
| urgent-tickets-2025 | number | 425 | 425 | yes | list_metrics, describe_table, run_sql | 9.7 s |
| open-tickets-2025-09 | number | 247 | 247 | yes | list_metrics, describe_table, get_metric | 8.7 s |
| open-invoice-share-2025 | number | 0.057747 | 0.0577 | yes | describe_table, run_sql | 8.8 s |
| payments-2025-11 | number | 278348 | 278348 | yes | list_metrics, describe_table, run_sql | 11.1 s |
| top-plan-customers-2025 | label | Team | Team | yes | list_metrics, get_metric | 8.7 s |
| signups-2024 | number | 675 | 675 | yes | list_metrics, describe_table, run_sql, get_metric | 10.5 s |
| avg-seats-business-2025 | number | 23.0769 | 23.0769 | yes | list_metrics, describe_table, describe_table, run_sql | 11.6 s |
| net-new-mrr-2025-09 | number | 22378 | 22378 | yes | list_metrics, get_metric | 9.0 s |
| partner-signups-2025 | number | 145 | 145 | yes | list_metrics, describe_table, run_sql, get_metric | 10.7 s |
| ie-mrr-2025 | number | 12888 | 12888 | yes | list_metrics, get_metric | 8.5 s |
| billing-tickets-q2-2025 | number | 249 | 249 | yes | list_metrics, describe_table, run_sql | 9.6 s |
| enterprise-arpa-2024 | number | 931.8767 | 931.88 | yes | list_metrics, get_metric | 8.4 s |
| mid-market-active-2025-03 | number | 241 | 241 | yes | list_metrics, get_metric | 8.3 s |
| enterprise-mrr-share-2025 | number | 0.503793 | 0.5038 | yes | list_metrics, get_metric | 9.7 s |
| plan-changers | number | 164 | 164 | yes | describe_table, run_sql | 8.7 s |
| void-invoices-2024 | number | 20264 | 20264 | yes | describe_table, run_sql | 8.8 s |
| top-churn-segment-2025-08 | label | smb | smb | yes | list_metrics, get_metric | 9.6 s |
| worst-churn-month-2025 | label | 2025-06 | 2025-06 | yes | list_metrics, get_metric | 8.9 s |
