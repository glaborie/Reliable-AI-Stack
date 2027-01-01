# Scripted model is the default, behind one Model Client seam

The project exists to teach the loop, the gate, and the ledger, and it must run from a clean clone and in CI with no API key and no network. So the default `Model Client` mode is **Scripted** (hand-written typed proposals from a fixture), with **Live** (OpenAI-compatible endpoint) and **Replay** (recorded live responses re-issued deterministically) as opt-in modes behind the same seam. The scripted fixtures are first-class, reviewed artifacts — they *are* the adversarial test cases.

**Considered Options**: require a live API key to run anything (rejected: visitor friction, non-deterministic CI, cost); commit recorded live sessions as the only fixtures (rejected: provider/model snapshots churn, tie the repo to one vendor). **Consequences**: honest `pass^k` numbers exist only in Live mode and never gate CI; Scripted mode proves the harness, the grader, and every fault path deterministically.
