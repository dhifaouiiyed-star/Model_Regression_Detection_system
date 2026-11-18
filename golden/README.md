# Golden dataset

`v1.json` is the ground truth the eval pipeline scores every prompt/model change against.
Schema and validation live in `src/mrds/golden.py`; `tests/test_golden.py` guards the file.

> **Provenance:** v1.0.0 was LLM-generated at the project owner's request, not hand-written.
> Every case starts with `"verified": false`. Review a case, fix it if needed, then set
> `"verified": true`. When all cases are verified, set `provenance.human_verified` to `true`.

## Case format

```json
{
  "id": "gc-0042",
  "input": "the raw email text",
  "expected": {
    "category": "billing",
    "acceptable_categories": ["account"],
    "summary": "Customer ... (one sentence)."
  },
  "expected_difficulty": "easy | medium | hard",
  "tags": ["ambiguous", "..."],
  "notes": "What this case tests and what the model could get wrong.",
  "verified": false
}
```

## Rules

- **IDs are permanent.** `gc-NNNN`, never reused, never renumbered. Runs are compared by ID.
- **One primary category.** `acceptable_categories` lists *other* defensible answers for
  ambiguous cases and requires the `ambiguous` tag. Strict accuracy accepts only the primary;
  lenient accuracy also accepts the alternatives. Both are reported.
- **Summaries** are one English sentence, usually starting with "Customer", ending with a period,
  describing the issue support must act on (not its consequences).
- **Tags** come from the fixed vocabulary in `Tag` (`golden.py`). They describe what makes a case
  hard, not its topic.
- **No few-shot overlap.** Inputs must not repeat the examples in the current prompt.

## Versioning (`dataset_version`, semver)

| Change | Bump | Comparable with older runs? |
|---|---|---|
| Label, expected summary or input of an existing case changed; case removed | MAJOR (new file, e.g. `v2.json`) | No |
| Cases added | MINOR | Yes, on shared case IDs |
| Notes, tags, difficulty, `verified` changed | PATCH | Yes |

## Adding a case

1. Append it with the next free ID.
2. Bump the MINOR version.
3. Run `pytest -m "not integration"`.
