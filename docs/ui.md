# The Chainlit UI

`src/beacon/ui/chat.py` is a conversational front end for the agent. `src/beacon/ui/app.py` is a
separate Streamlit viewer, launched with `streamlit run`, which renders a finished run's output
directory as a page.

## Launch it

```bash
export ANTHROPIC_API_KEY=...          # or whatever your gateway calls it
export ANTHROPIC_BASE_URL=...         # only if a gateway sits in front of the API; omit otherwise
export BEACON_MODEL=...               # only to override the default model; omit otherwise
PYTHONPATH=src chainlit run src/beacon/ui/chat.py -w
```

`-w`/`--watch` reloads on save; drop it for a demo. Add `--port 8877` to pick a port, and
`--headless` to stop it opening a browser tab automatically. Chainlit listens on `:8000` by
default and prints the URL it picked.

The first two variables are read only by the ordinary Anthropic SDK path
`beacon.agent.runtime.AgentRuntime` uses: `ANTHROPIC_BASE_URL` if set, `ANTHROPIC_API_KEY`
always. `BEACON_MODEL` names the model to run, and exists so a gateway that publishes its own
model names can be pointed at without editing the source. If `ANTHROPIC_API_KEY` is missing the
app still starts -- it says so in the conversation the first time you ask it to analyse
something, rather than failing at import time or leaving you looking at a blank reply.

Each browser session gets its own working directory under the system temp dir
(`beacon-chat-*`), created on connect and left in place after the chat ends -- it holds every
layer the agent fetched, the ranking, the maps, the sweep, and the manifest, so a session can be
inspected after the fact. Nothing is written into the repository.

## Why a conversation

A person deciding where to put flood-mitigation money does not ask one question. They ask a
question, look at the answer, and ask the next one, the way they would of a colleague who did
the analysis -- "why is this tract so high", "what if we ignore the unpopulated ones".

Answering that means the agent's tools -- `run_code` against the layers it already staged, chief
among them -- have to still be attached after the ranking ships, not only during the run that
produced it. Chainlit's session model keeps a Python object (the workspace, the manifest, the
sandbox) alive for as long as the browser tab is, so the agent that answered the first question
is the same one still holding the data for the fortieth.

The transcript reflects that: it only grows downward, with narration, tool calls, questions and
the report all staying rather than replacing one another, because that is what makes it read as
one conversation with an analyst rather than a sequence of pages about one.
