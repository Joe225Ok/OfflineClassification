"""K+1 classification of IoT network flows (CIC IoT-DIAD 2024): K known classes plus one answer, "I do not know".

Modules, in pipeline order:

- config: paths, classes and design constants
- data: section 1, labels from the folders, cleaning, capped sampling, time split
- features: section 2, rule filter and SHAP ranking
- gate: section 3, the OOD gate (Mahalanobis, Isolation Forest, k-NN distance, 2-of-3 vote)
- models: section 4, the four models, temperature and per-class thresholds
- metrics: sections 5 to 9, the result tables
- plots: the figures
- pipeline: runs every section in order
- safeguard: asks before overwriting results, stages, backs up and restores
- cache: cached models and safe cache writes
- deploy: inference on new flows with the fitted system (the bundle export, loading, cleaning and answers)
"""
