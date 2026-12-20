# Fake News Detection — Model Evaluation Report

**Selected Best Model:** `Linear Support Vector Machine`
**Test Set Size:** 12,736 articles

## Model Comparison (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9343 | 0.9350 | 0.9454 | 0.9402 | 0.9839 |
| Multinomial Naive Bayes | 0.8657 | 0.8952 | 0.8543 | 0.8742 | 0.9358 |
| Linear Support Vector Machine | 0.9437 | 0.9452 | 0.9521 | 0.9487 | 0.9873 |

## Best Model Error Analysis (`Linear Support Vector Machine`)

- **True Negatives (FAKE correctly predicted as FAKE):** 5,394
- **False Positives (FAKE misclassified as REAL):** 384
- **False Negatives (REAL misclassified as FAKE):** 333
- **True Positives (REAL correctly predicted as REAL):** 6,625

### Understanding False Positives vs. False Negatives

- **False Positive (FAKE labeled as REAL):** Misleading or fabricated content is presented as likely authentic, risking misinformation spread.
- **False Negative (REAL labeled as FAKE):** Legitimate journalism is wrongly flagged as fake. In real-world moderation or news-ranking systems, false negatives can cause wrongful suppression/censorship of factual reporting and erode user trust in both legitimate outlets and the detection tool itself.

> **Disclaimer:** This system performs statistical text classification based on patterns in the training corpus. It is **not** an independent fact-checking or truth-verification system.
