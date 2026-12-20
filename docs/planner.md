# Closed-loop reference planner

The deterministic reference integrates the existing graph selector and frozen qDKT adapter. At each step it rebuilds candidate context, computes target KC proxy gains, selects the highest gain, generates threshold feedback and updates the model state. The external target KC set must be supplied explicitly and remain fixed. Simulated interactions use catalog tags, not official observed interaction concepts. Repeated questions are allowed to match the existing baseline convention; report repetition in subsequent evaluation.

This is a reference implementation, not the proposed final Agent or evidence of learning. It uses a single simulator and its own gains, so it remains vulnerable to model-specific exploitation. The next stage should compare matched candidate pools and independent evaluator trajectories. No test split access.
