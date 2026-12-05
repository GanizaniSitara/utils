# Search memory before starting a task

If your agent has the MemPalace MCP tools, copy the block below into its standing instructions, such as `AGENTS.md` or `CLAUDE.md`. Use it in each client that shares the same memory store.

> At the start of a conversation, call `mempalace_search` before planning or investigating. Choose two to four key phrases from the request. When the tool supports a context field, include enough background to distinguish this task from similar ones. Omit credentials and unnecessary personal details.
>
> Read the top matches. Use a relevant prior decision or diagnosis as your starting point. Check the live system for facts that may have changed, and distinguish the user's decisions from earlier agent suggestions.
>
> Search again after a context reset, when the topic changes, or when the user says the issue has been solved before. Skip the lookup for a purely mechanical action unrelated to prior work.
>
> Access the memory store through its MCP tools. If the service is unavailable, report that and leave its database files alone.
>
> Before finishing, file any confirmed, reusable diagnosis, correction or user decision in an existing room. Skip transient progress, duplicate notes and facts already maintained in the project's own records.
