# Fake News Detection — Model Evaluation Report

**Selected Best Model:** `Linear Support Vector Machine`
**Test Set Size:** 7,821 articles

## Model Comparison (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9923 | 0.9895 | 0.9965 | 0.9929 | 0.9994 |
| Multinomial Naive Bayes | 0.9613 | 0.9646 | 0.9639 | 0.9642 | 0.9923 |
| Linear Support Vector Machine | 0.9972 | 0.9965 | 0.9983 | 0.9974 | 0.9998 |

## Best Model Error Analysis (`Linear Support Vector Machine`)

- **True Negatives (FAKE correctly predicted as FAKE):** 3,567
- **False Positives (FAKE misclassified as REAL):** 15
- **False Negatives (REAL misclassified as FAKE):** 7
- **True Positives (REAL correctly predicted as REAL):** 4,232

### Understanding False Positives vs. False Negatives

- **False Positive (FAKE labeled as REAL):** Misleading or fabricated content is presented as likely authentic, risking misinformation spread.
- **False Negative (REAL labeled as FAKE):** Legitimate journalism is wrongly flagged as fake. In real-world moderation or news-ranking systems, false negatives can cause wrongful suppression/censorship of factual reporting and erode user trust in both legitimate outlets and the detection tool itself.

> **Disclaimer:** This system performs statistical text classification based on patterns in the training corpus. It is **not** an independent fact-checking or truth-verification system.
