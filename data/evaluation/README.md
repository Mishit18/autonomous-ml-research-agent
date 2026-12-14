# Locked evaluation data

`manifest-v1.json` pins the exact bytes of `locked-v1.jsonl`. The suite contains 400 deterministic
synthetic cases, balanced at 40 cases across each release category. Every case invokes a real
ExperimentForge contract or component; it is not an LLM-graded questionnaire.

The case corpus contains no private, personal, or real-user data. Regeneration is deterministic:

```powershell
python scripts/build_locked_evaluation.py
experimentforge evaluate-locked
```

Changing either case semantics or expected results changes the corpus checksum and must be reviewed
as a benchmark change. Release metric thresholds remain governed by the acceptance contract.
