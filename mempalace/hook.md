# Automatic MemPalace recall

Use this hook alongside the [search-first instructions](search-first.md) with an agent that accepts `UserPromptSubmit` events and the `hookSpecificOutput.additionalContext` response. It requires Python 3.10+ and a local MemPalace HTTP MCP server that accepts stateless tool calls. Both Python files must stay together.

## Register the hook

For Claude Code, merge this entry into the existing `hooks` object in your user settings. For a Codex CLI with compatible command hooks enabled, use its hooks configuration and change `--agent claude` to `--agent codex`. Substitute the absolute paths to your existing interpreter and this checkout. On Windows, forward slashes work inside quoted paths.

```json
{
  "hooks": {
    "UserPromptSubmit": [{
      "hooks": [{
        "type": "command",
        "command": "\"/path/to/python\" \"/path/to/utils/mempalace/mempalace_recall_hook.py\" --agent claude",
        "timeout": 3
      }]
    }]
  }
}
```

## What data moves

The hook sends up to 250 characters of search terms, up to 1,000 characters of prompt context, and potentially the working directory's final component to the **local** memory server. The default endpoint is `http://127.0.0.1:8765/mcp`. Set `MEMPALACE_MCP_HTTP_URL` for another loopback port and supply `MEMPALACE_MCP_HTTP_TOKEN` through the hook environment if your server requires it. The client disables HTTP proxies and redirects.

Up to two relevant excerpts and their source labels enter the agent's context. A hosted model can therefore receive private memory content. Enable this only for a memory store you are comfortable sharing with that agent. Short acknowledgements skip lookup. An unreachable server or an empty result leaves the prompt usable.

The hook stores deduplication state and diagnostic counts in `~/.cache/mempalace-recall/`. To verify registration, submit a question about a harmless entry in your own store, then check the latest diagnostic record for the `injected` gate.
