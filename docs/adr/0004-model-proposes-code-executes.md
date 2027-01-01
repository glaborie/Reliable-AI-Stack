# The model proposes, code executes — and idempotency keys are derived in code

The model emits only structured `Proposal` values; host code validates them, runs the gate, computes the `Idempotency Key`, and executes the side effect. The key is derived in code from `(Request Id, payment_id, amount_cents)` and is deliberately absent from the tool schema, because a model that could supply its own key could vary it on a retry and defeat the ledger. Binding the key to the caller's `Request Id` (not the `Run` Id) is also what makes a second Run for the same request return the first Run's receipt.

**Considered Options**: let the model pass an idempotency key argument (rejected: model-controlled dedupe is no dedupe); let a model SDK loop execute tools directly (rejected: the gate and the ledger need the seam between proposal and execution). **Consequences**: `issue_refund`'s schema has no key field; the runtime owns `Request Id` stability end to end (CLI, API, eval runner all accept it).
