# Running at zero cost

Every mini-system here is local and stdlib-only.
`trending_lab.free_tier` removes the remaining friction:

- **`ResultCache`** — memoises pure-function results (profiles,
  scans, evaluations) by a hash of their inputs, with a TTL and size
  cap. `cache.cached` wraps any callable.
- **Bundled offline datasets** — `sample_rows()` for the
  data-quality demo and `sample_manifest()` for the Kubernetes
  scanner, so demos run with no fixture download and no account.
  The sample manifest intentionally contains a risky setting so the
  scanner has something real to report.
- **`offline_mode()`** — reads `TRENDING_LAB_OFFLINE` so demos and
  CI can assert they never touch the network.

```python
from trending_lab import data_quality, free_tier

cache = free_tier.ResultCache()

@cache.cached
def assess(rows_key, rows):
    return data_quality.assess(rows)
```

Standard library only; nothing here makes network calls.
