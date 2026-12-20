# Vertical graph agent refactor

The policy now controls graph retrieval and expansion before resource selection. The goal phase excludes learner history and KT; the learner phase can query prefix evidence and see local KT values. The same bounded workspace validates expansions, provenance, goal retention and connectivity. Existing deterministic selection and rollout remain baselines.

This first interface accepts a callable policy and explicit target IDs. It does not yet parse natural-language goals, expose node definitions, automatically carry goal graphs into learner phases, invoke an LLM, or integrate with rollout. Seed expansions must be replayed in valid order. No new educational facts are generated. Tool failures currently fail closed. Next: enrich metadata, implement structured model tool calls and phase orchestration, then test on real data.
