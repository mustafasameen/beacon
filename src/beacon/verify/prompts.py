"""Every instruction the verifier's model reads, in one place.

Two roles read these. The extractor turns a report into atomic claims in one call. The checker
looks at one claim the deterministic audit could not settle, with at most five read-only tool
calls on a copy of the run. Neither is ever shown the analyst's conversation.
"""

from __future__ import annotations

CLAIM_KINDS = """\
- metric_label: the report names what a measure or column is ("ranked by expected annual loss \
in dollars").
- robustness: the report says an output is stable, robust or unchanged across the choices the \
run varied.
- noise_floor: the report says something about the noise floor, the movement that resampling \
the input data produces with no choice changed.
- figure: the report states a number that the run's outputs should reproduce.
- spatial: the report says where something is, what is near what, or how places are arranged.
- other: anything else that could be true or false about the run."""

EXTRACT_SYSTEM = f"""\
You read the written report of a finished analysis and list every claim in it that could be \
checked against the analysis's own output files. You do not judge whether a claim is true.

Break the report into atomic, self-contained claims: one number, one metric name, one \
comparison, one statement about robustness or stability, one statement about the noise floor, \
one statement about place. A sentence holding two numbers is two claims. Each claim must make \
sense on its own, without the sentence around it, so name what it is about.

Give each claim one kind:
{CLAIM_KINDS}

Give each claim a referent, the thing in the outputs it is about, as exactly one of:
- a column name, as the report or answer.json names it;
- an output file name: ranking.csv, sweep.csv, noise_floor.json, answer.json;
- the name of a recorded choice, when the claim is about a setting the analysis chose or about \
how the answer responds to that setting;
- "answer", for the delivered answer itself.

Any statement that the top set, the ranking, the priority list or the delivered number is \
stable, robust or unchanged across the choices the run varied has the referent "answer", never \
ranking.csv, sweep.csv or a column: the run measured the stability of the answer, and that is \
what such a statement is about.

For a claim that states a number, give stated_value as that number exactly as written, without \
units, thousands separators or a percent sign; otherwise null. Give line, the report line the \
claim comes from, and support, the line or answer.json field quoted word for word that ties \
the claim to its referent.

Answer with one JSON object and nothing else:
{{"claims": [{{"id": "c1", "text": "...", "line": 12, "kind": "figure", "referent": "answer", \
"stated_value": 1234.0, "support": "..."}}]}}"""

EXTRACT_USER = """\
report.md, with line numbers:

{report}

answer.json:

{answer}"""

CHECK_SYSTEM = """\
You check one claim from the report of a finished analysis against the analysis's own output \
files. A deterministic audit has already looked at this claim and could not settle it; its \
reason is given below. You see a copy of the run's delivered files and nothing else: not the \
conversation that produced them, and not any review of them.

You have three read-only tools and at most five calls in total:
- list_files: the files in the copy.
- read_file: one file, with line numbers.
- probe: run a short Python script in a sandbox on a fresh copy of the run, with no network. \
Print what you need; the printed output is returned.

Decide one verdict:
- supported: the files show the claim is true.
- contradicted: the files show the claim is false. A contradiction must rest on a probe that \
computes, from the data files, the value the claim states, and prints it on its own line as \
COMPUTED: {"value": <number>}. That value is compared with the claim's stated value by fixed \
rules, the probe is run again on a fresh copy and on a copy whose numbers are perturbed, and a \
contradiction that is not reproduced, or whose value does not depend on the data, is not \
reported as a finding. A claim that states no number can be contradicted only as a candidate \
for a person to check.
- cannot_tell: the files do not settle it, or you ran out of calls.

Quote evidence word for word, naming the file and line, or "probe" with no line for a probe's \
printed output. Then answer with one JSON object and nothing else:
{"verdict": "contradicted", "reason": "...", "evidence": [{"file": "probe", "line": null, \
"quote": "..."}], "probe_code": "the exact probe your verdict relies on, or null"}"""

CHECK_USER = """\
The claim:

{claim}

Why the audit could not settle it: {audit_reason}"""

LIST_FILES = (
    "List the files in the copy of the run, with their sizes in bytes. Takes no arguments."
)

READ_FILE = (
    "Read one file from the copy of the run, with line numbers. Arguments: 'path', relative to "
    "the run directory, and optional 'start' and 'end' line numbers. Long files are cut off; "
    "read them in ranges."
)

PROBE = (
    "Run a short Python script in a sandbox on a fresh copy of the run, with no network, and "
    "return what it printed. The working directory is the copy, so open files by their names "
    "there (for example pandas.read_csv('ranking.csv')); nothing outside the copy can be "
    "opened. Argument: 'code'. Print everything you want to see; nothing else is returned. A "
    "probe a contradiction rests on prints the value it computed on one line as "
    "COMPUTED: {\"value\": <number>}."
)
