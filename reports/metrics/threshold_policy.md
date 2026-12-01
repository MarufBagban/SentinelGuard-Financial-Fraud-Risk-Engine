# Fraud Threshold Policy

This file summarizes candidate decision thresholds for fraud-risk review.

## Recommendation

- Recommended policy: `cost_optimized`
- Status: `target_not_met`
- Rationale: No threshold satisfied both project targets. Cost-optimized policy is provided as a fallback, not as a claim that project targets were achieved.

## Cost assumptions

- False-positive cost: `1.0`
- False-negative cost: `10.0`
- Interpretation: A false negative is configured as more expensive because missing fraud is usually more costly than reviewing a legitimate transaction.

## Policy candidates

| Policy | Status | Threshold | Precision | Recall | FPR | Flagged rate | Cost | Rationale |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cost_optimized | available | 0.280 | 0.137 | 0.780 | 0.415 | 0.444 | 291.000 | Minimizes expected business cost using configured false-positive and false-negative costs. |
| balanced_f1 | available | 0.550 | 0.429 | 0.293 | 0.033 | 0.053 | 306.000 | Maximizes F1 to balance precision and recall. |
| high_recall | available | 0.270 | 0.128 | 0.805 | 0.465 | 0.491 | 305.000 | Achieves recall greater than 80% while minimizing cost. |
| high_precision | available | 0.720 | 0.700 | 0.171 | 0.006 | 0.019 | 343.000 | Maintains precision of at least 70% while preserving as much recall as possible. |
| review_capacity | available | 0.460 | 0.350 | 0.341 | 0.054 | 0.076 | 296.000 | Keeps the flagged/review rate at or below 10%. |
| target_compliant | target_not_met | n/a | n/a | n/a | n/a | n/a | n/a | No tested threshold simultaneously achieved recall greater than 80% and false positive rate below 5%. |

## Project performance targets

- Fraud recall: `> 80%`
- False positive rate: `< 5%`
- Inference latency: `< 100 ms`

These are target requirements, not confirmed achievements.

## Notes

- These policies are decision-support artifacts, not automatic approval rules.
- A target_not_met status means no tested threshold satisfied that policy requirement.
- The recommended fallback policy is not guaranteed to meet every project performance target.
- Thresholds should be reviewed with business, compliance, and operations stakeholders before deployment.
- The demo dataset is synthetic; threshold values should not be reused for real banking data without validation.
- Target compliance is assessed on the supplied threshold search data, normally validation data. It does not establish performance on unseen test data.
