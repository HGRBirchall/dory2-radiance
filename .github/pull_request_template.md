<!-- MindReport PR standard v1. Keep every heading in this order.
     The description describes the current head commit; put history in comments.
     If a section does not apply, write "None" and explain why. -->

```yaml
pr_standard: 1
type:              # feature | fix | research | docs | ci
risk:              # normal | low | client-output
changes_results:   # yes | no: does a calculated number, verdict or default change?
tested_sha:        # commit on which every result below was run
depends_on: []     # PRs that must merge first, for example [39]
decisions_open: 0  # number of items under "Decisions needed"
state:             # ready | hold
```

## Summary
<!-- At most five lines: the problem, then what changes for the user. -->

Closes #

## What changed
| Change | Where | Why |
|---|---|---|
|  |  |  |

## Effect on results
<!-- If changes_results is yes, give the same case before and after, with units.
     If no, explain how the reference case stayed identical. -->
| Case | Before | After |
|---|---:|---:|
|  |  |  |

## Screenshots
<!-- Required when a screen, report or chart changes. Use the same case and window size,
     synthetic data only, and pin links to a full commit hash. Otherwise write
     "No visible change". -->
| Before | After |
|---|---|
|  |  |

What to look at:

## Checks
<!-- One row per claim. Commands must run as written from a clean checkout. -->
| Claim | Command or steps | Result |
|---|---|---|
|  |  |  |

Environment:
Not run, and why:

## Decisions needed
<!-- Number D1, D2. Give options, a recommendation and who decides. -->

## Limits and out of scope

## Review guide
<!-- Files in reading order and where you are least sure. -->
1.

Pre-PR review (who or what, rounds, findings still open):
Written by (agent and model, or person):
