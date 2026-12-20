# Data contract

Place this repository alongside processed/ and kt-experiment/. Read the frozen upstream exports; never regenerate them here.

Verified against upstream docs/KT_HANDOFF.md and src/pipeline/preprocess_kc_graph.py:
- processed/data/questions/question_kc.json: question ID to KC ID list.
- processed/data/questions/items.jsonl: question_id and kc_mapping_source.
- processed/data/graph/ability_graph_v2/direct_node_relations_v1_4/kc/preprocessed_v1/kc_graph_preprocessed_v1.json: schema kc-merged-preprocessed-v1; nodes[].id; edges[].source_id, target_id, relation.
- Prefix question IDs with Q: and retain KC: IDs. Preserve mapping provenance, including metadata fallback.
- Candidate prerequisites are retrieval hints, not verified mandatory learning constraints.

Run from repository root:
    python -m pip install -e .
    python -m dynamic_lpr audit --processed ../processed
    python -m unittest discover -s tests -v

Audit is read-only and prints counts and hashes. Ability and KT history adapters are not implemented yet. No official test access.
