"""Check the published resource grouping and the listed founding dependencies."""
import json
from pathlib import Path


def audit(schema):
    services = schema["services"]
    assert len({row["id"] for row in services}) == len(services) == 12
    resources = list(dict.fromkeys(r for row in services for r in row["resources"]))
    assert len(resources) == 20
    ownership = [[int(r in s["resources"]) for r in resources] for s in services]
    assert all(sum(column) == 1 for column in zip(*ownership))
    gram = [[sum(x * y for x, y in zip(si, sj)) for sj in ownership] for si in ownership]
    assert all(gram[i][j] == 0 for i in range(12) for j in range(12) if i != j)
    levels = {row["id"]: row["level"] for row in services}
    assert set(levels.values()) == set(range(8))
    assert all(levels[a] > levels[b] for a, b in schema["founding_examples"])
    assert all(levels[a] == levels[b] for a, b in schema["same_layer_observation"])
    return {"services": len(services), "resource_groups": len(resources),
            "levels": len(set(levels.values())), "ownership_column_sums": [sum(c) for c in zip(*ownership)],
            "gram_diagonal": [row[i] for i, row in enumerate(gram)],
            "off_diagonal_nonzero": sum(gram[i][j] != 0 for i in range(12) for j in range(12) if i != j),
            "checked_founding_edges": len(schema["founding_examples"]),
            "checked_observation_edges": len(schema["same_layer_observation"])}


if __name__ == "__main__":
    source = Path(__file__).with_name("ownership.json")
    print(json.dumps(audit(json.loads(source.read_text(encoding="utf8"))), indent=2))
