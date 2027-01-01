# Context summarization is deterministic — no LLM summarization

Older `Turns` collapse into the code-generated `Action Log` instead of being summarized by a model call. An LLM summary adds a call, drifts run to run, and busts the `Cacheable Prefix` that prompt caching depends on; the sections above it (instructions, rules, tool schemas) must stay byte-identical across every Turn of a Run. Everything volatile — current time, fresh `Confirmed Facts`, recent turns — lives below the prefix.

**Considered Options**: a cheap-model rolling summary (rejected: extra cost and latency, non-deterministic summaries break prefix stability and trace diffs); sending the full history (rejected: the failure the context builder exists to fix). **Consequences**: the summary's fidelity is limited to logged actions and extracted facts — anything narrative the model must remember has to be captured as a fact via `remember_fact` or a tool result, and a prefix-hash test enforces the invariant in CI.
