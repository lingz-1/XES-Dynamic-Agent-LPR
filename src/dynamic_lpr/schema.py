from dataclasses import dataclass
from enum import Enum

class Kind(str, Enum):
    KC = "kc"
    COMPETENCY = "competency"
    QUESTION = "question"

class Relation(str, Enum):
    PREREQUISITE_OF = "PREREQUISITE_OF"
    PARENT_OF = "PARENT_OF"
    SUPPORTS = "SUPPORTS"
    ASSESSES = "ASSESSES"
    REQUIRES = "REQUIRES"

@dataclass(frozen=True)
class Node:
    id: str
    kind: Kind

@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    relation: Relation
    provenance: str

@dataclass(frozen=True)
class Observation:
    question: str
    correct: bool
    step: int

@dataclass(frozen=True)
class Goal:
    targets: tuple[str, ...]
    budget: int

    def __post_init__(self):
        if not self.targets or self.budget <= 0:
            raise ValueError("Nonempty targets and positive budget required")
