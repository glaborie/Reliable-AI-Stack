# Single agent behind a router; multi-agent orchestration is out of scope for v1

The video's multi-agent rules — fan out reading across workers, centralize writes, never all-to-all, give each worker a goal, format, and limits — are captured as design guidance for later, but v1 ships one agent behind the `Router`. Parallel read calls batched inside one loop already demonstrate the read-fan-out pattern without an orchestration layer, and a second agent would dilute the single-scenario walkthrough. Recorded here so the absence reads as a deliberate boundary, not an oversight.

**Consequences**: adding an orchestrator is a future milestone that lands after an eval baseline exists to prove it helps; any multi-agent PR must cite measurements against that baseline.
