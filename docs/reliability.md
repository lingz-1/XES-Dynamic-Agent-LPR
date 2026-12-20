# Reliability research boundary

Observed: KT updates improve subsequent response prediction overall. Selected high-gain actions show large cross-model discrepancies. Historical residual calibration, low-rank decomposition and graph transfer have not shown stable improvements on development data.

Next experiment: compare single-model greedy selection, mean model gain, conservative minimum model gain and disagreement-penalized selection under matched candidates and budget. Freeze diagnostic probes and use shared random numbers where applicable. Report each model separately; if possible reserve an additional evaluator not used in planning. Model agreement is not causal evidence or a guarantee of real learning gain.

Do not reuse the nonnegative single-response Brier deterioration as a ground-truth reliability label. Do not claim calibration methods succeeded.
