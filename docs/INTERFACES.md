# Interfaces 

| Function | Owner | Returns |
|---|---|---|
| `detector.predict.get_flagged_cases(n)` | Muneeb | `list[DetectorOutput]` |
| `detector.predict.get_case(txn_id)` | Muneeb | `DetectorOutput` |
| `detector.graph.get_account_history(account_id, limit)` | Muneeb | `list[dict]` |
| `detector.graph.get_graph_context(account_id)` | Muneeb | `dict` |
| `rag.retriever.retrieve(query, top_k)` | Abrar | `list[RetrievedChunk]` |
| `rules.engine.evaluate_rules(txn, graph_ctx)` | Abrar | `list[RuleHit]` |
| `agent.agent.investigate(case)` | Moeen | `InvestigationReport` |
| `validator.validate.validate_report(report, case)` | Moeen | `ValidationResult` |
| `evaluation.compare.run_comparison(n_cases)` | Dayyan | metrics table |

Data classes are in `src/finagent/schemas.py`.
