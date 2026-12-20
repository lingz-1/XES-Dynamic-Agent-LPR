# Candidate selection prototype

Three modes share goal, prefix, eligible questions and maximum candidate budget: kc_only ranks by KC evidence, fixed ranks by direct target evidence without learner history, dynamic combines both. The fixed and dynamic modes may include direct-only questions; report actual candidate counts and coverage, do not call unequal pools a strictly matched comparison. KC-only here is a candidate-ranking ablation, not a complete competency-free LPR baseline, because target expansion still uses KC-competency associations.

Candidate prerequisite closure is contextual only. The additive score is an unvalidated heuristic; it is not a learned shared-specific model. Future experiments must separate candidate generation from ranking, compare equal-size pools, and evaluate on held-out tasks.
