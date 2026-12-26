# Security boundaries

The optional Qwen3 experiments are read-only. The offline Agent HTML embeds a small four-class student and synthetic examples. It has no payment or approval endpoint. Use only invented messages, including in the local input box. Order and currency masking is limited to supported patterns and does not remove all identifying information. The session-local queue rechecks each ticket when opened. Its output is advisory and may become stale immediately afterward. The host must independently validate a current grant and approval at use time.

This demonstration runs on synthetic orders. The local operator is trusted and owns the SQLite file, host commands, grant amounts, approvals and policy. Anyone who can run those commands or edit the database is inside that trust boundary. There is no identity service, independent reviewer authentication, payment integration or service SLA.

Customer messages and model responses are untrusted data. The only model actions are lookup and refund. Strict decoding rejects unknown keys, repeated keys, surrounding prose, invalid identifiers and fractional, negative or boolean cents. The application executes decisions inside a SQLite write transaction. A receipt is unique per ticket. Distinct tickets can represent separate authorizations against one order.

The offline demo and replay do not require a provider. The model benchmark accepts a local HTTP loopback origin only. A local provider is another program and may handle data according to its own policies. Legacy text screening can send prompts to external services only through an explicitly selected provider. Use synthetic data. Keep keys, server logs, customer messages and database files out of source control.

Report verification recomputes decisions and counts. A digest can detect changes relative to a trusted copy. A user with write access can replace both files and digests. Neither replay nor a digest can independently certify the author, model weights, time measurements or integrity of an operator-controlled machine.

Send private issue reports to the maintainer through the channel that supplied the project. Include the version and a minimal synthetic example. Exclude credentials and customer data.
