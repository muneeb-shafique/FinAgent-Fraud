"""Print retrieval suggestions for manually sourcing each AML rule."""

from __future__ import annotations

import yaml

from finagent.config import load_config, path
from finagent.rag.retriever import retrieve


def main() -> None:
    config = load_config()
    rules_path = path(config["paths"]["rules"])
    with rules_path.open(encoding="utf-8") as file:
        rules_data = yaml.safe_load(file) or {}

    for rule in rules_data.get("rules", []):
        if not isinstance(rule, dict):
            continue
        name = str(rule.get("name", rule.get("id", "Unnamed rule")))
        description = str(rule.get("description", ""))
        query = " ".join(part for part in (name, description) if part).strip()
        print(f"\n{rule.get('id', '')}: {name}")
        print(f"Query: {query}")
        chunks = retrieve(query, top_k=3)
        if not chunks:
            print("  No retrieval results.")
            continue
        for rank, chunk in enumerate(chunks, start=1):
            print(f"  {rank}. source={chunk.source}; page={chunk.page}")


if __name__ == "__main__":
    main()
