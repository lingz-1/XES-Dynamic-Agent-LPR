# Competency import

Verified upstream export_lpr_ability_graph_v03.py. Use the lpr_graph_v0.3_queryable directory. Ability nodes retain upstream A: IDs. High/medium TASK_EVIDENCE_FOR edges are candidate KC-level associations, not causal support. Direct REQUIRES_ABILITY_EVIDENCE records retain their original judgment and evidence; they are not yet activated as positive edges until the judgment vocabulary is audited. Do not propagate KC-level evidence to all questions.

The descriptive KC summary uses only official static question tags and observations before cutoff. It is a prototype, not the authoritative KT interaction label adapter. Actual interaction concepts must take precedence once the history adapter is implemented.
