# Team, ownership and workflow

| Member | Role | Folders (only edit these) |
|---|---|---|
| Muneeb (2024-ds-36) | Detector | src/finagent/detector/, models/ |
| Abrar Ali (2024-ds-16) | RAG + Pakistan rules | src/finagent/rag/, src/finagent/rules/, data/rules/ |
| Moeen (2024-ds-26) | Agent + Validator | src/finagent/agent/, src/finagent/validator/ |
| Dayyan (2024-ds-24) | App, evaluation, docs, repo admin | src/finagent/app/, evaluation/, docs/, config/ |

## Rules to avoid collisions
1. One owner per folder. Need a change elsewhere? Ask the owner or open an issue.
2. `schemas.py` is frozen after Day 1.
3. Work against `finagent.mocks` until the real module is ready.
4. Branch per member, PR into `main`, one reviewer, merge daily.
5. Shared files (requirements.txt, config.yaml): add lines only, tell the group chat.
