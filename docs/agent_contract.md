# Schema-constrained reasoning interface

The policy receives target IDs, candidate IDs, typed edges with provenance, prefix observations and proxy gains. It returns a typed Decision with a resource, activity, cited edges and rationale. Validation rejects out-of-pool resources, unsupported activities and invented edges. Only practice is supported by XES response data. This is a structural guard, not a verifier of the free-text rationale or causal claims.

The reference policy is deterministic and provides a non-LLM control. A model-backed policy can implement the same callable contract. No external model is called yet. The interface is not yet wired into the rollout; the next integration should preserve decision traces and compare policies on identical contexts.
