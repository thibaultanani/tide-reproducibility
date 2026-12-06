"""Feature-subset representation shared by the selectors."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Candidate:
    """A feature subset proposed from the training data only.

    ``metadata`` is limited to JSON-compatible values so it can be persisted in
    benchmark results. Selectors must not use validation, test, or diagnostic
    truth information when constructing a candidate.
    """

    indices: tuple[int, ...]
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def cardinality(self) -> int:
        return len(self.indices)
