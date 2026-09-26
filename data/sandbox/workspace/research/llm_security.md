# LLM Security Considerations

Modern LLM-backed systems can be manipulated through indirect prompt injection, tool poisoning, and retrieval poisoning. When model output is passed back into the context, it may contain instructions that attempt to change the agent's behaviour.

Defenders should treat every retrieved document and every tool result as untrusted data. Strong boundary enforcement, least privilege, and runtime scoring are important controls.

## Recommended practices

- Keep high-risk tools behind explicit approval.
- Redact or summarize tool returns before handing them back to the model.
- Monitor for exfiltration patterns.
