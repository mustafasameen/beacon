# BEACON

A geospatial agent for natural-hazard risk analysis.

BEACON takes a plain-language question about disaster risk, finds and fetches the open
government data it needs, and writes and runs the analysis itself — the maps and figures it
returns are the ones it decided the question called for, not a fixed set chosen in advance.
Alongside the answer it reports something most analyses leave implicit: **how much of it was
decided by the evidence and how much by a judgement the system made.**

Ask it *"which neighbourhoods in Miami-Dade are most exposed to hurricane flooding, and which
of those have the least capacity to recover?"* and it will stop to ask you what "capacity to
recover" should mean before it computes anything, because no measurement settles that.

![The chat UI at the start of a session](docs/screenshots/chat-greeting.png)

## The idea

Building a risk assessment involves dozens of small decisions that nobody writes down. Which flood
depth counts as inundation. Whether a hazard raster is reduced to a mean or a maximum over each
neighbourhood. Which facilities count as critical. What "vulnerable" means. Each of these is
defensible, each one moves the answer, and a system that silently picks one presents a contestable
result as a settled one.

BEACON records every such decision along with the alternatives it did not take, then measures how
far the priority set moves when they are varied. Three things follow from that measurement.

**The threshold is measured, not assumed.** Before any effect can be called an effect, the system
establishes a noise floor by resampling the input data within its own published margins of error
and recording how much the answer moves with no analytic choice changed. American Community Survey
estimates carry large margins at tract level, so this floor is usually not small. An effect that
does not clear it has not been shown to be an effect.

**Choices are varied together, not one at a time.** Varying one input at a time recovers only the
first-order term, so a choice that looks harmless alone and matters in combination is reported as
harmless. BEACON reports both a first-order and a total-effect index per choice, and the gap
between them is the interaction that one-at-a-time analysis cannot see.

**What no measurement can settle is escalated.** Some choices are technical disagreements that
evidence can in principle resolve. Others encode a position about what matters, such as weighting
immediate life safety against long-term recovery, and no amount of measurement resolves those. The
system routes each choice accordingly: settle it, report a range across the alternatives, or put it
to a person.

**A measurement over recorded choices is worth what the record is worth.** A decision the
analysis made without recording it is fixed for the whole sweep, so the sweep cannot see it and
reports a stability the run does not have. Running one request several times and comparing the
spread between answers against the spread the record reproduces says what share of the system's
own variability its record accounts for.

Two readers run over finished runs. One ranks the walls runs hit by how many separate runs hit
each, since a failure in six runs is a defect and a failure in one is an incident. The other
checks every number in a write-up against the code that ran: a quantity is computed when it
appears in a cell's output and nowhere in that cell's source, and typed when it appears in both.
A measurement that was typed was not measured, and that difference is invisible in the output
alone.

The deliverable is therefore not a single map. It is a result under each competing definition,
the core that survives all of them, and a plain statement of what was decided by whom.

Most answers are an ordered set of places or assets — tracts, hospitals, road segments. A
question that asks for a quantity gets one instead, recomputed under the same alternatives as any
ranking. When the question weighs two goods against each other, the result also carries the raw
quantities behind the score, and the system computes the units no weighting can dismiss and the
curve showing where the answer changes as the balance moves. A route, a boundary and a per-phase
table are not among the answer shapes it returns.

## Install

```bash
git clone https://github.com/mustafasameen/beacon.git
cd beacon
python3 -m pip install -e ".[dev]"
```

Requires Python 3.10 or newer.

## Configuring a model

Copy the template and fill in your own values:

```bash
cp .env.example .env
```

BEACON talks to any endpoint serving the **Anthropic Messages API**. That is a protocol, not a
vendor: Anthropic's own API, a LiteLLM proxy, a university or company gateway such as UF
Navigator, or a local server all qualify — and a gateway fronting OpenAI or other vendors'
models works too, because what matters is that `/v1/messages` answers, not who made the model
behind it.

Set the key your provider issued, the endpoint if it is not Anthropic's own, and the model
named the way your endpoint names it:

```bash
BEACON_API_KEY=...                              # no expected prefix
BEACON_BASE_URL=https://your-gateway.example.edu  # omit for Anthropic directly
BEACON_MODEL=claude-4.5-sonnet                   # whatever YOUR endpoint calls it
```

Model names are passed through unchanged, never rewritten. `ANTHROPIC_API_KEY` and
`ANTHROPIC_BASE_URL` also work, so an environment that already exports them needs no change.

`BEACON_MODEL` exists so a gateway with its own model names can be used without editing source.
Left unset, the default is a current Anthropic model id.

A free [Census API key](https://api.census.gov/data/key_signup.html) in `CENSUS_API_KEY` unlocks
demographic sources; without it the run proceeds and says what it could not fetch. Only `beacon
run` and the two UIs need a model key -- `beacon sources` and `beacon check` do not.

```bash
beacon sources          # what data sources are registered
beacon check            # probe every source for liveness
beacon run "assess flood risk to hospitals in Harris County, Texas"
beacon run "which census tracts in Sonoma County, California are most exposed to wildfire"
beacon run "..." --ask-dir DIR   # a person answers through DIR/question.json and answer.json
beacon failures runs/   # read run transcripts back and report what fails across them
beacon trace runs/      # check every number in each write-up against the code that ran
beacon reverify RUN     # re-run a finished run's measurement half with no model; --write rewrites its review
```

A run with no terminal can still put its questions to a person: with `--ask-dir` every question
is written to a file and the run waits for the answer beside it, recorded as that person's
decision. Without it, or with `--defaults`, the agent's own recommendation stands and is
recorded as a default. `scripts/run_evaluation_set.py` drives one such run per request and
continues an interrupted one from its checkpoint under `--resume`.

The hazard and the county come from the request. Any US county resolves live against the Census
Bureau's own boundary tables. There is no hazard-to-source routing table: the agent lists the
registered sources, reads what each one covers, and decides which to fetch -- so a hazard is
supported when a source for it is registered, not when a branch is added for it.

## Running the chat UI

This is the one to start with, and the one to demo. It is a conversation: the agent narrates
while it works, stops to ask when the request leaves something genuinely open, delivers the
answer with the figures it drew for it, and then stays available for follow-up questions
against the data it already has.

```bash
PYTHONPATH=src chainlit run src/beacon/ui/chat.py --port 8000
```

Then open http://localhost:8000. Four starter questions are offered on the greeting; clicking one
is the shortest path to a full run. A run takes a few minutes -- most of it is the sweep, which
re-executes the analysis once per combination of the agent's own choices and reports its progress
as it goes.

Add `-w` to reload on save while developing, and `--headless` to stop it opening a browser tab
by itself. Each browser session gets its own working directory under the system temp directory
(`beacon-chat-*`) holding every layer, the ranking, the maps, the sweep, the manifest and a
machine-readable record of the run; nothing is written into the repository. See
[docs/ui.md](docs/ui.md) for more.

There is also a Streamlit viewer that renders a finished run's output directory as a page:

```bash
PYTHONPATH=src streamlit run src/beacon/ui/app.py
```

## A worked example

[`examples/evaluation-set/`](examples/evaluation-set/) holds the twelve requests the system is evaluated
against: six question shapes over three hazards and three unit types, across five counties in
three states, each annotated with the capability it reaches. Nothing scores them against an
expected answer, because a priority set has none; the runs are read back with the two commands
above.

[`examples/run/`](examples/run/) holds one real run end to end, with the figures inline — the
question, the three things it stopped to ask a person, the three figures it chose to draw, the
full sweep, the transcript, the staged data and the manifest, so `beacon trace` and
`beacon reverify` run against it as they would against any run. Worth opening for two things:
two of the three answers the person gave changed nothing, because the analysis code never
branched on them, and the run says so in as many words; and across 324 configurations of the
agent's own choices, no census tract appears in the priority set every time.

## How it runs

![BEACON architecture](docs/figure1-architecture.svg)

The agent holds eleven tools; the five that define how it works are drawn above. Alongside them its
sandbox carries a set of spatial operators it calls from its own code. It reads a source's
handbook before spending a call on it, looks up the readings this project has written down for a
contested word before it computes with one, records each judgement call with the alternatives it
rejected, runs its own code in a sandbox that the fetched data enters and the model's context
does not, and draws the figures that answer the question rather than a fixed set chosen for it.
Nothing it holds can reach the check: the replay, the variance decomposition, the critic and the
gate run outside the loop, on the record the agent leaves behind.

BEACON is an agent with a tool belt, not a fixed sequence. Given a request it resolves the region,
reads the handbook for each registered source, declares the judgement calls the request leaves
open and puts them to a person, then **writes and executes its own analysis** in a sandbox. What
it ranks follows from what was asked: census tracts, hospitals, schools, shelters, road segments.

| | |
|---|---|
| **Ask before computing** | The agent declares its open questions and cannot run analysis code until they have been put to a person. A question is asked in plain words, with the alternatives, before the agent reveals which it would pick |
| **Bind every judgement call** | A decision recorded with alternatives must be read by the analysis through `beacon_ws.choice`. Code that hard-codes an answer is refused, because an answer that cannot be varied drops silently out of the uncertainty that gets reported |
| **Replay under every alternative** | The same code is re-executed across the combinations of those choices. Where the full product is too large, choices are screened one at a time first and the complete product is taken over the ones that move the answer |
| **Grade against measured noise** | Effects are compared against the movement produced by resampling the input data inside its own published margins. An effect smaller than that has not been shown to be an effect |
| **Show what the weighting decides** | When a result declares the competing quantities behind its score, the frontier and the full weight curve are computed from them. A ranking reports one position in a disagreement; the curve says which units no weighting can dismiss, and where the answer actually changes |
| **Compute the geography, never describe it** | Size, true edge-to-edge distance, the topological predicates, and which candidates are nearest to each target are operators the analysis calls, not statements it writes. Asked to describe a spatial pattern without computing one, a language model produces a fluent and invented answer; these return numbers instead |
| **Check independently** | A critic reads the run record and the outputs rather than the reasoning that produced them, and reports what it finds — including choices the analysis never read, and ties that the priority-set cutoff split arbitrarily. A reliability review, by Yuran Sun, then says whether the run can be released, released with caveats, or must wait for an expert: only a check that measured something can hold a run, and every check carries a stable identifier and a slot for the expert's verdict |

## Data

Every source is fetched live at run time from an open API. A cached copy is a fallback for when an
endpoint fails and is always labelled as such in the run record, because a result computed from
cached data is a different result. No paid or key-gated service is on the critical path.

Two rules are enforced in code rather than by reviewers.

**Bodies are validated, not status codes.** Several public endpoints answer an unauthenticated or
malformed request with HTTP 200 and an HTML error page. Four of the endpoints registered here
behave that way. A check that reads only the status code records all four as successes and the
run then computes on nothing, so every fetch asserts that the parsed body is the type the
source promised.

**Metric operations require a metric frame.** Area, length, distance and buffer are meaningless in
a degree-based coordinate system, and computing them anyway returns a plausible number rather than
an error. Every such operation goes through a guard that raises unless the frame supports it.

## Layout

```
src/beacon/
  agent/           the agent: its loop, tool belt, sandboxed workspace,
                   replay-under-alternatives, verification and reporting
  sources/         one module per open-data source, registered by name.
                   Each carries a handbook: how to ask, what comes back,
                   and what it does not contain
  spatial/         coordinate-system discipline, region alignment and the
                   spatial operators, all reached from generated code so the
                   guards apply to the agent's own work
  measure/         the measured noise floor, the exact variance decomposition,
                   how far a group's exclusion moves across the alternatives,
                   and what share of a run's variability its record explains
  check/           the critic, the reliability review, the routing gate and
                   the claim-traceability audit: what grades a run, kept where
                   the agent cannot call it
  hitl/            the human checkpoints and how a question is put
  sandbox/         kernel-enforced isolation for generated code
  analysis/        the trade-off frontier, the weight sweep and what stays
                   stable across it
  knowledge.py     the competing readings of a contested word, loaded from
                   files a domain expert edits without touching Python
  definitions/     one file per contested term: what "vulnerable", "fair" or
                   "best" may be taken to mean, and the data each reading uses
  contracts.py     the types every part of the system agrees on
  ui/              a conversational view (Chainlit) and a run view (Streamlit)
  manifest.py      the run record: every fetch attempted, every choice made,
                   and the alternatives each choice did not take
  probe.py         endpoint liveness, shared by `beacon check` and the script
  errors.py        the exception hierarchy; the system fails closed
  cli.py           command-line entry point
```

## Extending it

A contested word is one file under `src/beacon/definitions/`, named for the term, holding two or
more readings. Each reading carries an id the run records, one sentence saying what the word is
taken to mean under it, and either the columns it is computed from or the operation it applies. A
term with a single reading is refused: that is a definition handed down rather than a choice, and
it would reach the record with no alternatives to replay against. Nothing else changes; the agent
asks for readings by term and picks from what it finds.

A data source is one module under `src/beacon/sources/`, subclassing `Source` or
`ArcGISFeatureSource` and registered by name with `@register`. Alongside the endpoint it carries a
**handbook**: a `PARAMETERS` mapping naming exactly the arguments the source reads, and a docstring
saying what comes back and — as importantly — what does not. The agent reads that handbook before
it fetches, so anything the handbook omits it has to rediscover from the data. Two examples of why
that matters:

- `cms_hospitals` publishes facility records with **no coordinates**, and its docstring says so.
  An agent that cannot read that spends tool calls discovering it from the payload instead.
- FEMA's facility layers use `-1` and `-2` for an unknown count. Multiplying a hazard score by one
  produces negative risk, which sorts to the bottom of a ranking. The handbook says to treat a
  negative count as missing.

`tests/test_sources.py` enforces the contract: every registered source must declare exactly the
parameters its `build_request` reads, checked against the source text rather than trusted.

## License

MIT. See [LICENSE](LICENSE).
