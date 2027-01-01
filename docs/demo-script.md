# 90-second demo script

Synced to the `just` commands. No API key or `.env` is needed.

1. **Bootstrap (0:00–0:10)**
   ```bash
   just bootstrap
   ```
   Seeds deterministic commerce data (six orders, policy v3) and two customer memories into SQLite.

2. **Route away from the agent (0:10–0:25)**
   ```bash
   just demo-route
   ```
   Shows one Request per branch: `order_status` handled by `fixed_workflow` with zero model calls, `refund policy` answered by `direct_answer` with `policy:v3`, legal wording handed to `human` with `needs_human`, and the duplicate-charge goal routed to `agent`.

3. **Featured refund through compose (0:25–0:55)**
   ```bash
   just demo
   ```
   Builds and starts `commerce-mock`, `agent-runtime`, and `evals`. Inside `agent-runtime` the featured Request runs:
   - Turn 1: lookup order `ord_4471` -> ALLOW.
   - Turn 2: list payments -> finds `pay_4471_a` and `pay_4471_b` at 4000 cents each.
   - Turn 3: propose `issue_refund` for `pay_4471_b` -> policy gate returns REQUIRE_APPROVAL because 4000c > 2500c threshold; approver `appr_001` approves; ledger key derived in code executes exactly one refund.
   - Turn 4: finish -> `Stop: reason=completed`.
   The output prints one progress line per Turn plus the stop summary and trace path.

4. **Evals (0:55–1:15)**
   ```bash
   just evals
   ```
   Runs all 28 scripted cases (20 core + 8 adversarial) five times each. The scorecard shows per-case pass rate, `pass^5 = 1.000`, and `routed_without_agent`; failures would name the failing grader and first divergent step with its trace path.

5. **Trace viewer (1:15–1:30)**
   ```bash
   just trace-view <run_id>
   ```
   Writes a self-contained `trace.html` with route bar, step cards, gate badges, approval cards, tool results, stop banner, and recent-turns toggle. The same page is shown in the README screenshot.
