# Model Context Protocol (MCP) Summary

MCP separates a host application, a client, and a server. Tools are exposed by the server and invoked by the client on behalf of the model.

Security-sensitive operations should be registered with narrow descriptions, and the gateway should evaluate every call against a policy before execution.

## Tool risk categories

- Filesystem reads are typically low risk.
- Database reads and identity lookups expose sensitive data.
- Messaging and shell execution are high risk.
