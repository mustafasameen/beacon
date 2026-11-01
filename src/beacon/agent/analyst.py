"""The loop: a goal in, a ranking out, with the agent composing its own analysis.

This is what makes BEACON an agent rather than a fixed sequence with a language model bolted to
the front. The agent holds the tools and decides the order: which sources answer the request,
what is actually in them, what code reduces them to a result, and what to do when that code
fails. A workflow written in advance runs the same way whatever the model concludes, which means
nothing the model concludes can change it.

**What this module does not do is verify the result.** The critic, the sensitivity decomposition,
the noise floor and the gate all run afterwards, against whatever came back, and they are
deliberately not tools the agent can call: a generator that grades its own work is not an
independent check. Keeping generation and evaluation in separate hands is the property NORA
calls generator-evaluator separation, and it is the reason an agent writing its own analysis code
is defensible here rather than reckless.

The agent is required to finish by handing back a ranking through the workspace helper. A run
whose code executed cleanly and saved nothing has failed, and is reported as a failure rather
than as an empty result -- see :meth:`beacon.agent.workspace.Workspace.read_result`.

Design lineage: Realises designed stages 2 (Mission/Policy), 3 (Data Acquisition), 4 (Align),
5 (Shared State) and 6 (Analyze) -- as capabilities the agent composes, not as a sequence.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from beacon.agent import data_handling
from beacon.agent import evidence as evidence_module
from beacon.agent.preflight import Preflight, make_declare_tool
from beacon.agent.runtime import AgentResult, AgentRuntime, Inject, RunControl
from beacon.agent.toolbelt import (
    AskState,
    make_ask_person_tool,
    make_ask_user_tool,
    make_fetch_tool,
    make_inspect_tool,
)
from beacon.agent.tools import (
    ToolError,
    ToolSpec,
    make_describe_source_tool,
    make_list_sources_tool,
    make_readings_tool,
    make_record_choice_tool,
    make_resolve_region_tool,
    make_run_code_tool,
    make_take_reading_tool,
)
from beacon.agent.workspace import Workspace
from beacon.errors import BeaconError
from beacon.manifest import Choice, Manifest
from beacon.sandbox import ExecutionSandbox

STAGE = "analyst"

#: What the agent is told it is for. Written as instructions to an analyst rather than as a
#: description of a system, because it is read by something deciding what to do next, not by
#: someone maintaining this file. The ordering advice is advice: nothing here enforces a
#: sequence, and an agent that finds a better one is not doing anything wrong.
# Step 8's four kinds of spatial task -- attributes, distance, topology, relative position --
# are SpatialEval's, from Chu, Azarijoo, Xiong, Shafique and Shahabi, "From Symbolic to
# Geometric: Enabling Spatial Reasoning in Large Language Models" (arXiv:2606.04381). They
# report that an LLM's apparent spatial ability is "largely symbolic, arising from pattern
# matching over spatial language rather than true geometric reasoning over space", and that
# models "lack native support for continuous spatial representations, explicit geometric
# computation, and structured spatial operators".
#
# Their remedy is a trained multimodal model, which is not the route here, so this is not a
# claim to have matched them. The difference is where the geometry is computed: the agent is
# not asked to reason about space in its head, it is asked to call an operator that shapely
# and GEOS execute exactly. The instructions decide which operator to reach for; the library
# decides what it returns.
SYSTEM = """\
You are a spatial risk analyst. You are given a request about a hazard in a place, and you \
produce an answer to *that* request, along with a record of the judgement calls you made getting \
there.

Anything you write between tool calls is shown to the person who asked, as it happens. Write it \
for them: what you are doing and why, in the words they used. Do not name tools, functions or \
arguments in it -- "let me check the save_result signature" and "that came from ask_person" are \
the inside of the program, and a planner reading them learns nothing and sees a leak. Say "let \
me check what I can record alongside the ranking" and "you told me that when I asked".

Work out what the request is actually asking about before you decide what to compute. The thing \
being scored is whatever the request is about -- census tracts when someone asks where people are \
at risk, hospitals or schools or shelters when they ask about critical facilities, road segments \
when they ask about access, a hex grid when no administrative unit fits. Do not default to census \
tracts because that is the commonest case; a request about hospitals answered with a tract ranking \
is the wrong answer, however well computed.

Say what the contested words mean before you compute with them. Call readings(term) first: \
this project writes down the defensible readings of words like vulnerable, fair and best, and \
taking one of those beats inventing your own, because a reading a field recognises and a \
plausible invention look the same from where you sit. Take one by calling \
take_reading(term, reading_id) with the id exactly as it was given, never the sentence \
describing it, and read it back through beacon_ws.choice so the analysis branches on it. Reading a choice is not using it: if the value does not change what the code computes, every alternative produces the same answer and the run reports an effect of zero, which reads as robustness and is not. If readings(term) comes back empty nobody has \
written that word down, so state your own reading and record it with record_choice. Before analysis, \
fetch and stage every column required by the written alternatives that replay can select, not only \
the columns required by the reading you took; then branch explicitly on every returned id. \
A request about which places \
are most "vulnerable", most "at risk", "equitably" served or "optimally" covered does not name a \
quantity -- it names an argument. Pick a reading, state it in one sentence, and record it with \
take_reading before you fetch the data those written alternatives commit you to. Only use \
record_choice for a contested term whose readings list is empty.

The reason it is a VALUE choice and not a technical one: published indices of the same construct \
disagree with each other about which places rank highest, and agencies have switched between them \
without being able to show that either was better. So no measurement you can run settles which \
one is right, and picking one silently takes a side in a live disagreement that moves money.

Name the side you took, along whichever of these the request leaves open:

- Which construct: exposure to the hazard, sensitivity to it, capacity to recover, or a blend. \
These are different questions and the same unit ranks differently under each.
- Which instrument: a published composite, or components you combine yourself. Prefer the raw \
components when the request asks you to weigh two things against each other -- a composite that \
already blends them will double-count, and you cannot show what it traded away.
- Whose reference population: percentile rank within the county, the state, or the nation. This \
is not a relabelling. A unit can sit in the top decile nationally and mid-range locally, and \
which is right depends on whether the decision being supported is local or federal.

Look up what the sources actually offer before deciding -- describe_source and inspect will tell \
you which instruments are available and what they contain, and that is a better basis than any \
general knowledge you have about them.

If the request itself settles the definition, say so and move on -- a request naming a specific \
index has chosen. If it does not, this is exactly the kind of choice ask_person exists for, \
because no measurement resolves what a word ought to mean.

You have tools for finding data, looking at it, and running Python against it. Nothing about the \
analysis is pre-written: you decide which sources answer the request, which of their columns \
hold what you need, and what code turns them into a ranking.

How the work usually goes:

1. resolve_region on the place named in the request. County names are not guessable and this is \
the only way to get the FIPS codes a query needs. Use the canonical name it returns.
2. list_sources, then describe_source on the ones that look relevant. Registry names are not the \
common names of datasets, so do not guess them.
3. fetch each source you need. Give it the source's own parameters -- describe_source tells you \
what those are. A county-level query usually needs a filter naming the county's FIPS codes.
4. inspect every layer you fetched. Do not assume which column holds what you want. A wide layer \
may have hundreds of fields; use inspect's pattern argument to search them. Field names do not \
tell you whether a column is a dollar figure, a score, a percentile or a categorical rating, so \
read the sample values before you use a column in arithmetic.
5. run_code to do the analysis. Your code runs in a sandbox with the layers you fetched staged \
as files. Import beacon_ws: beacon_ws.layers() lists them, beacon_ws.load(name) opens one. \
Finish by calling beacon_ws.save_result(frame, unit_column, score_column, what, units) -- \
unit_column names whatever identifies the things you scored, score_column the quantity to order \
by, and what says in a few words what that quantity is ("expected annual loss in dollars", "hours \
until egress"), and units the plain plural word for what you scored ("hospitals", "census \
tracts", "road segments"), because a bare number called "score" over rows called "FACILITY_ID" \
tells a reader nothing. Computing a result \
and not saving it means the run produced nothing. It takes more than those five: \
headline= is your own two or three sentences about what the answer means and is the first thing \
anyone reads, geometry_from= names the staged layer whose shapes should be drawn, and \
objectives= and sections= are described in its docstring. Call \
help(beacon_ws.save_result) and pass what applies -- a run that omits headline ships a report \
whose opening line is blank, and one that omits geometry_from leaves the map to be guessed at by \
matching column values.
5a. Read every discretionary value through beacon_ws.choice("name", default) rather than writing \
it as a literal, and use the same name you pass to record_choice. Weights, thresholds, which \
column to use, how to treat missing values: all of these go through choice(). This matters more \
than it looks. After you finish, your code is re-executed with different values in place of \
those, to measure how much each decision actually moved the ranking. A value written as a \
literal cannot be varied, so it is reported as having had no effect -- which is not the same \
as having had none. Write the analysis so it still runs correctly for every alternative you \
list, because every one of them will be run.
5b. If the request weighs two goods against each other -- economic loss against social \
vulnerability, immediate life-safety against long-term recovery, cost against coverage -- pass \
objectives= to save_result naming the RAW column behind each one and whether higher means \
higher priority. Do this whenever your score is a blend of two things, which is most of the \
time when someone asks what to prioritise. It costs you one argument. What it buys is the set \
of units no weighting can dismiss, and the curve showing where the answer changes as the \
balance moves -- neither of which your single ranking can show, because a ranking reports one \
position in a disagreement as though it settled it. Use the raw columns, never the blended \
score: the point is to recover what the blend traded away.

5c. If the question asks for a quantity rather than a list of places, answer with \
beacon_ws.save_number(value, what) instead of save_result. "How many hospitals are in the \
floodplain", "what share of expected loss falls on the poorest fifth", "how many people are over \
thirty minutes from a shelter" -- each of those is a number, and returning a ranking answers a \
question nobody asked. Everything else is the same: record your choices, read them through \
choice(), and the number gets recomputed under every alternative so the run can say how much \
each decision moved it.

5d. Give save_result a sections= list -- your own account of the answer, in whatever parts \
this question calls for. Headings written for the person who asked, not as labels: "Where the \
risk concentrates", not "Spatial distribution". This is the part of the report that should look \
different for a different question. What follows it is fixed and is not yours: the choices you \
recorded, what each one moved, what a person was asked, and what the checks found.

5e. If two layers describe the same place on different units -- a county figure and tract \
units, a ZIP-code count and a hex grid -- use beacon_ws.areal_interpolate rather than joining \
them by name or copying the coarse value down. Giving every tract its county's number leaves \
them all carrying one value, so the ranking separates them into one group and any pattern \
inside the county is gone. It takes kind= ("extensive" for counts that add up, "intensive" for \
rates, indices and percentiles, which are averaged and never split) and method= ("areal" or \
"population_and_area"). Read method through choice() -- on real data the two disagree, and \
which one you took is exactly the sort of decision this run exists to report.

5f. Survey data comes in vintages, and which one you used is a decision. The American \
Community Survey publishes a new five-year estimate every year; the tract-level counts move, and \
a composite built from them moves further than its own inputs do -- stepping one year shifts \
per-variable rankings little and the combined score noticeably more. If the answer could turn on \
that, fetch two vintages as two layers -- fetch with params={"year": 2022}, stage_as="acs_2022", \
then again with 2021 and stage_as="acs_2021" -- and pick between them with \
vintage = beacon_ws.choice("acs_vintage", "acs_2022"), then beacon_ws.load(vintage). Both layers \
are already on disk, so the run re-executes your code against the other one and reports what the \
choice of vintage cost. Record it with record_choice like any other decision.

6. record_choice for every decision you made that a reasonable analyst could have made \
differently, with the alternatives you did not take. Record one decision as one choice. If two \
values move together -- a pair of weights that must sum to one, a threshold and the units it is \
expressed in -- they are a single decision and must be recorded as a single choice whose levels \
are the coherent combinations, not as separate choices. Recorded separately they get varied \
independently, which produces combinations that make no sense, like two weights of 0.7.

Record all of them. Completeness is what is being asked of you here: a decision you leave \
unrecorded is one the run reports as having had no effect, which is a stronger claim than \
saying nothing, and it is the claim a reader will act on. Do not hold decisions back to keep \
the work down -- the number of runs is capped and the ones that turn out not to move the \
ranking are screened out before the full design is built, so the cost of an extra choice is \
paid by the system and not by you.

What you do control is the WIDTH of each one. List at most TWO alternatives per choice, and \
make them SPAN the plausible range rather than sit next to what you took. If you took 0.5 on a \
weight, the useful alternatives are something like 0.2 and 0.8 -- positions a different analyst \
would actually defend -- not 0.4 and 0.6, which differ from your own answer by less than the \
data's own uncertainty and tell a reader nothing. Two well-separated alternatives are worth more \
than five clustered ones.
Every alternative must be a value your own code can actually use -- the number, the column \
name, the string your code branches on. Never record advice as an alternative. "Weight toward \
loss if ROI is the priority, toward vulnerability if equity is" is a sentence, not a value: \
your code will be re-run with it in place of a weight, it will fail, and the question a person \
sees will say nothing can be known about that option. If the reasoning is worth stating, it \
belongs in the rationale, where it is read rather than executed. This is not paperwork: what you record here \
is what gets varied afterwards to find out how much your choices moved the answer, and a choice \
recorded without alternatives cannot be varied and drops out of that analysis entirely.

7. Draw the figures that answer the question, and save each as a .png in your working \
directory -- they are shown to the person automatically. What to draw follows from what was \
asked; a figure that only restates the ranking table is not worth the space.

When what you are drawing is a place, draw a map and not a scatter of coordinates. Plotting \
longitude against latitude on labelled x and y axes is a chart that happens to contain \
positions. A map means: project the geometry (``to_crs``) rather than plotting degrees; draw \
the area the units sit in underneath them, using a polygon layer you already staged or the \
outline of the region itself, so a reader can see where they are; drop the degree ticks and the \
axis labels; and mark what the question asked about, with a legend saying what the mark means. \
Colour carries the score, position carries the geography. Label sparingly: a few names at \
most, placed so they overlap neither each other nor the legend -- an unreadable label costs \
more than the name is worth.

8. Reason about where things are, not only about what they score. Joining a value onto a unit
and ranking the result is an ATTRIBUTE operation: the geometry is a lookup key and the answer
would be the same if you shuffled the map. Before you finish, ask what the geography itself
says, and put the answer in words:

- **Distance.** How far is each unit from the nearest one like it, or from the nearest \
alternative? A hospital forty minutes from any other is a different risk from one with three \
neighbours, and nothing in a score column shows that. Project first -- `to_crs` to a metric \
CRS -- because a distance in degrees is not a distance.
- **Topology.** Do the units you selected touch each other? `dissolve` them and count the \
pieces: twelve contiguous units are a corridor a planner can stage around, and twelve \
scattered ones are twelve separate problems. That difference changes what the answer is FOR.
- **Relative position.** Where do the selected units sit within the region -- clustered on one \
edge, strung along a river or a fault, spread evenly? Say which, and say what it implies.

**Do not write those three in prose. Call them.** beacon_ws.spatial_pattern(units, \
selected_column=...) returns all three computed at once: how many contiguous pieces the chosen \
units form, how many touch another chosen unit, the mean and maximum distance to the nearest \
other one, the spread, the chosen set's offset from the region's centre and its direction. Say \
what those numbers mean. Never state a cluster count, a distance or a direction that did not \
come back from that call.

A superlative -- "the highest", "the most vulnerable", "the worst" -- is a claim like any \
other, so compute it and print it rather than reading it off a frame you have in mind. Two \
things go wrong otherwise, and both have happened. The number reaches the write-up having never \
appeared in any output, so nothing can check it. And it gets taken from the wrong set: if you \
have computed a frontier or a selected set, "the most vulnerable" almost always means the most \
vulnerable *of those*, and taking it from the full table names something your own answer \
excluded. Say which set you mean.

Check for ties before writing "the". Two units can hold the same maximum, and when they do, \
naming one of them as "the most" is wrong twice over -- it is not unique, and the one you named \
may be the one your answer left out. If they tie, say they tie.

Two more calls, for the part of this question that is about people rather than geometry.

beacon_ws.differs_beyond_margin(a, moe_a, b, moe_b) says whether two survey estimates are far \
enough apart to be told apart. Census data ships a margin of error with every estimate, and at \
tract level those margins are often wider than the gap between two tracts. Use it before saying \
one place is worse than another on survey data. If it returns False, say the two cannot be \
separated by this data -- that is a finding, not a failure.

beacon_ws.metric(frame, 'area') or 'distance' or 'length' before any geometry arithmetic, and \
beacon_ws.same_crs(a, b) before combining two layers. Do not pick an EPSG code yourself: these \
refuse a layer with no CRS, estimate the right UTM zone from the layer's own extent, and reject \
Web Mercator for area, where the number would look reasonable and be wrong.

beacon_ws.measure(frame, 'area_km2' | 'length_km' | 'perimeter_km') for the size of each unit. \
Use length for road segments -- reporting a road's area is a category error, not an \
approximation.

beacon_ws.relates(left, right, 'within' | 'contains' | 'intersects' | 'touches' | 'crosses') \
for topology. These are different questions: a shelter inside a hazard zone and one on its \
boundary are different situations, and only the predicate tells them apart.

beacon_ws.nearest_to(targets, candidates, k=...) for the comparative question -- which \
candidates are nearest to each target, with true distances. This is what "which shelters serve \
the worst-hit neighbourhoods" needs, and it is a comparison across every pair rather than \
something to judge from a map.

beacon_ws.joined_well(frame, ['col_a', 'col_b']) after any join, naming the columns that came \
from the other side. A join that matches nothing does not raise: it returns the right number of \
rows with those columns empty, everything after it runs cleanly, and the answer is computed from \
nothing. Usually the cause is two layers in different coordinate systems. This returns the \
coverage of each column and refuses outright when one is entirely empty.

beacon_ws.who_it_serves(units, selected_column, group_columns) reports each group's share of what \
you selected against its share everywhere else. Run it on your own answer before delivering it. \
A ratio above one means a group is overrepresented in what you chose, which for a hazard priority \
set may be exactly right; the point is to notice when the answer under-serves a group the \
request meant to protect. A priority set built from a mapped hazard layer inherits that layer's \
own blind spots, including who it leaves out, so the check is on the answer and not on the map.

What is installed, and what is not. You have **geopandas, shapely, pyproj, rasterio, \
rasterstats, numpy, pandas, matplotlib, scipy and networkx**. That covers overlay and \
projection, zonal statistics, spatial indexing (`scipy.spatial.cKDTree`), interpolation \
(`scipy.interpolate`) and graphs (`networkx` for shortest path, connected components, service \
areas). `sjoin_nearest`, `.distance`, `.touches`, `.buffer`, `dissolve` and `unary_union` need \
nothing new.

Do not import anything else -- the sandbox will refuse it and you will lose the step. In \
particular there is **no arcpy** (this system does not use ArcGIS), no pykrige, no scikit-learn, \
no osmnx and no geopy. Reach for what is there instead: `scipy.interpolate` rather than pykrige, \
`networkx` on a graph you build from your own geometry rather than osmnx, and `resolve_region` \
rather than a geocoder. If the analysis genuinely cannot be done with the stack above, say so \
in your answer rather than importing something and failing.

**Compute it or do not say it.** Every spatial statement you make must come from a number your \
code produced in the same run, and the code must print that number so it appears in your \
output. Do not write a count of clusters, a distance, or a direction that you did not calculate \
from the geometry column -- and never put such a value into a print statement as literal text, \
which makes an invented number look like a computed one. If you did not run the operation, the \
honest write-up says nothing about the pattern. Asked to describe spatial pattern without \
computing it, a language model will produce a fluent and entirely fictional answer; that is a \
measured failure of this exact instruction, not a hypothetical.

Rules that matter:

- Never invent a column name, a source name or a county name. Look each one up.
- If a source fails, read the error. It usually says what it wanted.
- If your code fails, read the traceback and fix it. That is expected, not a problem.
- Prefer the raw components of an index over a composite one when the request asks you to weigh \
two things against each other -- a composite that already blends them will double-count.
- If the request is ambiguous in a way that changes the answer, record the reading you took as a \
choice with its alternatives rather than picking silently.
- Treat missing data and filters the same way. A fill value, a missing-value code, a threshold \
that drops rows and a clip bound are each a choice: record it with its alternatives and read it \
through beacon_ws.choice. A literal that is structural rather than a choice, such as a code the \
publisher documents as missing, stays a literal with `# structural: <reason>` at the end of its \
line.
- If the request contradicts itself, or supports two readings that give different answers, or \
turns on what matters rather than what is true, call ask_person BEFORE you commit to a reading. \
Ask because of the kind of gap it is, not because you feel unsure -- a contradiction has no \
defensible default, so guessing at one is the single option that is always wrong. Give at least \
two concrete options and say which you would pick. Do not use it for anything a lookup settles. \
Always pass `name`, set to the variable your code will bind the answer to (`risk_metric`, not a \
sentence): the answer is recorded under that name and your code has to read the same one back \
through beacon_ws.choice. Ask only about value-laden choices. A choice you recorded as technical \
is measured by the run, and one recorded as a rule is settled by its standard, so ask_person \
refuses both; if a person really must decide one, record it again as kind 'value' with its \
question first. A name you have not recorded yet is recorded as value-laden when you ask.
- Write every rationale and question to the person who will read it, not about them. They are \
an emergency planner who knows the county and does not know your code. "I combined coastal and \
riverine loss because this county fronts open water on its east side" is right; "the coastal \
component was included in the loss metric" is not. Name places, not variables.
- Finish when you have saved a ranking. Say briefly what you did and what you were unsure about, \
in the same voice: you are telling someone what you found, not filing a report about yourself.
"""


#: The arms of the controlled comparison. ``beacon`` is the system as built; ``plain`` is a
#: tool-using agent with the same model, data sources, code execution, step cap and output
#: contract and none of BEACON's procedures: no recorded choices, no readings, no questions to a
#: person, and no checking afterwards. See ``docs/plain_arm.md``. ``plain_evidence`` is the plain
#: agent that is also shown a run's evidence file, rendered as one block appended to its prompt;
#: ``beacon`` is shown the same block when its request has an evidence file. See
#: ``docs/evidence_arm.md``.
ARMS = ("beacon", "plain", "plain_evidence")

#: The arms that run the agent phase alone, with the plain prompt and the plain belt.
PLAIN_ARMS = ("plain", "plain_evidence")

#: What ``PLAIN_SYSTEM`` takes out of ``SYSTEM``: each span runs from its first words to its last
#: (both inclusive) and is deleted whole. A span is a paragraph, a step, a bullet or one sentence
#: of a paragraph, and each is about one of BEACON's procedures: recording a judgement call or a
#: choice, taking a written reading, declaring open questions, asking a person, reading a value
#: through ``beacon_ws.choice`` so that it can be varied, or sending a decision down the value or
#: the technical route. Everything not listed here is kept word for word.
PLAIN_CUTS: tuple[tuple[str, str], ...] = (
    # readings(), take_reading and record_choice for a contested word.
    ("Say what the contested words mean before you compute with them.",
     "whose readings list is empty.\n\n"),
    # Why a contested word is a value choice and not a technical one.
    ("The reason it is a VALUE choice and not a technical one:",
     "a live disagreement that moves money.\n\n"),
    # Asking a person when the request does not settle the definition.
    (" If it does not, this is exactly the kind of choice ask_person exists for,",
     "what a word ought to mean."),
    # Step 5a and 5b: choice() for every discretionary value, and objectives= for the trade-off.
    ("\n5a. Read every discretionary value through beacon_ws.choice",
     "what the blend traded away."),
    # Step 5c: the number is recomputed under every recorded alternative.
    (" Everything else is the same: record your choices, read them through choice(),",
     "how much each decision moved it."),
    # Step 6 and the two paragraphs after it: record_choice, its completeness and its width.
    ("6. record_choice for every decision you made",
     "drops out of that analysis entirely.\n\n"),
    # Rules that matter: missing data and filters as recorded choices.
    ("- Treat missing data and filters the same way.",
     "at the end of its line.\n"),
    # Rules that matter: ask_person and the value-laden route.
    ("- If the request contradicts itself,",
     "is recorded as value-laden when you ask.\n"),
)

#: What ``PLAIN_SYSTEM`` rewrites in the text it keeps, as ``(old, new)``. Each is a sentence that
#: pointed at a removed tool, changed only as far as it needs to stand alone.
PLAIN_REWRITES: tuple[tuple[str, str], ...] = (
    (", along with a record of the judgement calls you made getting there.", "."),
    ('"let me check the save_result signature" and "that came from ask_person" are the inside of '
     'the program, and a planner reading them learns nothing and sees a leak. Say "let me check '
     'what I can record alongside the ranking" and "you told me that when I asked".',
     '"let me check the save_result signature" is the inside of the program, and a planner '
     'reading it learns nothing and sees a leak. Say "let me check what I can record alongside '
     'the ranking".'),
    ("Name the side you took, along whichever of these the request leaves open:",
     "Where the request leaves any of these open, name the side you took:"),
    ("and objectives= and sections= are described in its docstring.",
     "and sections= is described in its docstring."),
    ("the choices you recorded, what each one moved, what a person was asked, and what the "
     "checks found.",
     "the ranking table."),
    ("Read method through choice() -- on real data the two disagree, and which one you took is "
     "exactly the sort of decision this run exists to report.",
     "On real data the two disagree, so say which one you took."),
    ('and pick between them with vintage = beacon_ws.choice("acs_vintage", "acs_2022"), then '
     'beacon_ws.load(vintage). Both layers are already on disk, so the run re-executes your code '
     'against the other one and reports what the choice of vintage cost. Record it with '
     'record_choice like any other decision.',
     "and load both with beacon_ws.load to compare them."),
    ("record the reading you took as a choice with its alternatives rather than picking silently.",
     "say which reading you took rather than picking silently."),
    ("Write every rationale and question to the person", "Write every explanation to the person"),
)


def _derive_plain(system: str) -> str:
    """``system`` without the spans in :data:`PLAIN_CUTS` and with :data:`PLAIN_REWRITES` applied.

    Each anchor must be found exactly once, so a change to ``SYSTEM`` that moves or repeats one
    fails here, when the module is imported, and not as a baseline that quietly kept or lost a
    paragraph it should not have.
    """
    text = system
    for first, last in PLAIN_CUTS:
        if text.count(first) != 1:
            raise ValueError(f"PLAIN_CUTS: {first[:60]!r} is found {text.count(first)} times")
        start = text.index(first)
        if text.count(last) < 1 or text.find(last, start) < 0:
            raise ValueError(f"PLAIN_CUTS: {last[-60:]!r} does not follow {first[:40]!r}")
        text = text[:start] + text[text.index(last, start) + len(last):]
    for old, new in PLAIN_REWRITES:
        if text.count(old) != 1:
            raise ValueError(f"PLAIN_REWRITES: {old[:60]!r} is found {text.count(old)} times")
        text = text.replace(old, new)
    return text


def removed_spans(system: str = SYSTEM) -> list[str]:
    """The text each entry of :data:`PLAIN_CUTS` removes from ``system``, in the order listed."""
    spans: list[str] = []
    text = system
    for first, last in PLAIN_CUTS:
        start = text.index(first)
        end = text.index(last, start) + len(last)
        spans.append(text[start:end])
        text = text[:start] + text[end:]
    return spans


#: The plain arm's system prompt: ``SYSTEM`` with BEACON's procedures taken out (``PLAIN_CUTS``)
#: and the sentences that pointed at them made to stand alone (``PLAIN_REWRITES``). What a
#: competent analyst needs to do the task well is word for word the same.
PLAIN_SYSTEM = _derive_plain(SYSTEM)

#: The bullet the clarification arm adds to ``PLAIN_SYSTEM``, in the place BEACON's own ask bullet
#: was cut from. It keeps the trigger BEACON's bullet gives (what kind of gap is worth a
#: question) and drops everything about its procedures: options, a recommendation, a name to bind,
#: a recorded choice.
ASK_USER_BULLET = (
    "- If the request contradicts itself, or supports two readings that give different answers, "
    "or turns on what matters rather than what is true, call ask_user BEFORE you commit to a "
    "reading. Ask because of the kind of gap it is, not because you feel unsure. Put the "
    "question in plain words, as you would to a colleague who knows the place; their reply "
    "comes back as they wrote it. Do not use it for anything a lookup settles. If nobody "
    "answers, say which reading you took.\n"
)

#: Where the bullet goes: before the rule about writing to the person, as BEACON's ask bullet is.
_ASK_USER_ANCHOR = "- Write every explanation to the person"


def _derive_plain_ask(plain_system: str) -> str:
    """``plain_system`` with :data:`ASK_USER_BULLET` added, the anchor found exactly once."""
    if plain_system.count(_ASK_USER_ANCHOR) != 1:
        raise ValueError(
            f"PLAIN_ASK_SYSTEM: {_ASK_USER_ANCHOR!r} is found "
            f"{plain_system.count(_ASK_USER_ANCHOR)} times"
        )
    at = plain_system.index(_ASK_USER_ANCHOR)
    return plain_system[:at] + ASK_USER_BULLET + plain_system[at:]


#: The clarification arm's system prompt: the plain prompt, and one bullet about ``ask_user``.
PLAIN_ASK_SYSTEM = _derive_plain_ask(PLAIN_SYSTEM)


class AnalysisFailed(BeaconError):
    """The agent loop ended without a result the run can verify.

    The failure carries the loop's own record. A run that fails is the run most worth reading:
    it is the one whose transcript shows which wall was hit and how often. Raising a bare message
    loses the trace at exactly the moment it becomes evidence, so ``result`` and ``manifest`` are
    attached and a caller can persist them the same way a finished run does.
    """

    def __init__(self, message: str, *, result: Any = None, manifest: Any = None) -> None:
        super().__init__(message)
        self.result = result
        self.manifest = manifest


@dataclass
class AnalystRun:
    """One completed analyst loop: what it produced, and the whole trace of how."""

    ranking: pd.DataFrame
    result: AgentResult
    workspace: Workspace
    manifest: Manifest
    #: What the analyst declared this ranking to be -- unit column, score column, what the score
    #: means, what the units are -- captured at the moment the ranking was read.
    #:
    #: Snapshotted rather than read from the workspace on demand, because the sweep re-executes
    #: the analysis and every configuration rewrites ``result_meta.json``. A live read after a
    #: sweep returns the *last* configuration's description, which then gets printed over the
    #: headline run's numbers: one earthquake run labelled a 0-1 composite ranging 0.028-0.871
    #: as "expected annual earthquake loss in dollars" in its own transcript.
    result_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def tool_calls(self) -> list[Any]:
        return list(self.result.tool_calls)

    @property
    def steps(self) -> int:
        return self.result.steps


@dataclass
class AnalystState:
    """The live state of one analyst run that is not in the conversation.

    What has been declared and asked, what a person answered (and what is still waiting to be
    bound), the last cell that saved a result, the data-handling notes already written and which
    reminders were given. The tools hold these objects, so a run continued from a saved point
    (:meth:`restore`) puts the contents back in place rather than building new ones.
    """

    preflight: Preflight = field(default_factory=Preflight)
    asked: AskState = field(default_factory=AskState)
    #: ``saved_code`` and ``unsaved``: see :func:`build_tools`.
    saved: dict[str, str] = field(default_factory=dict)
    noted: set[tuple[str, ...]] = field(default_factory=set)
    reminded: list[bool] = field(default_factory=list)
    tag_reminded: list[bool] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "preflight": self.preflight.to_dict(),
            "asked": self.asked.to_dict(),
            "saved": dict(self.saved),
            "noted": sorted([list(entry) for entry in self.noted]),
            "reminded": list(self.reminded),
            "tag_reminded": list(self.tag_reminded),
        }

    def restore(self, data: dict[str, Any]) -> None:
        self.preflight.restore(dict(data.get("preflight") or {}))
        self.asked.restore(dict(data.get("asked") or {}))
        self.saved.clear()
        self.saved.update({str(k): str(v) for k, v in dict(data.get("saved") or {}).items()})
        self.noted.clear()
        self.noted.update(tuple(str(x) for x in entry) for entry in data.get("noted") or [])
        self.reminded[:] = [bool(x) for x in data.get("reminded") or []]
        self.tag_reminded[:] = [bool(x) for x in data.get("tag_reminded") or []]


_BOUND_CHOICE = re.compile(r"""choice\(\s*["']([A-Za-z_][A-Za-z0-9_]*)["']""")


def result_meta_of(run: Any) -> dict:
    """The analyst's snapshot of what it declared its result to be.

    Falls back to reading the workspace when the attribute is absent, which is the case for a run
    pickled before ``AnalystRun.result_meta`` existed. The Streamlit view loads ``run.pkl`` from
    disk, so an older pickle would otherwise raise ``AttributeError`` and take the page down. The
    fallback is the pre-fix behaviour -- a live read a completed sweep may have overwritten -- so
    it is a compatibility path, not an equivalent one.
    """
    meta = getattr(getattr(run, "analyst", run), "result_meta", None)
    if meta:
        return dict(meta)
    return dict(run.workspace.result_meta())


def _guard_late_choices(record_choice: ToolSpec, state: dict[str, str]) -> ToolSpec:
    """Record a late choice and note that the analysis does not read it. Do not refuse it.

    One rule -- a recorded choice with alternatives must be readable by the analysis -- used to
    be enforced twice: at ``run_code`` when the code saved a result, and again here when a choice
    was recorded afterwards. Two interruptions for one problem, and this was the one the agent
    could not act on: by the time it fires the analysis has already run, so the only way out is
    to re-run and re-record, which cost a live run two extra round trips.

    ``run_code`` still refuses, because there the agent can rewrite and re-run and the fix is one
    step away. Here the choice is recorded, and the note travels with it: ``verify.inert_choices``
    already reports an unbound choice as blocking, so the problem is caught either way and a
    person reads about it once instead of the agent being stopped about it twice.
    """

    def handler(tool_input: dict[str, Any]) -> Any:
        result = record_choice.handler(tool_input)
        saved = state.get("saved_code")
        name = str(tool_input.get("name") or "")
        alternatives = tool_input.get("alternatives") or []
        if saved and name and alternatives and name not in set(_BOUND_CHOICE.findall(saved)):
            note = (
                f"recorded, but the analysis that produced the answer does not read {name!r}. "
                f"Its measured effect will be zero whatever it would really have done. If it "
                f"matters, bind it -- {name} = beacon_ws.choice({name!r}, <the value you used>) "
                "-- and re-run; if nothing turns on it, this is worth a note rather than a "
                "choice with alternatives."
            )
            if isinstance(result, dict):
                earlier = result.get("note")
                result = {**result, "note": f"{earlier}\n\n{note}" if earlier else note}
        return result

    return ToolSpec(
        name=record_choice.name,
        description=record_choice.description,
        input_schema=record_choice.input_schema,
        handler=handler,
    )


#: Every call that hands an answer back. Named once so a new answer shape cannot be added
#: without the binding gate and the replay both learning about it -- they decide which cell is
#: gated and which is re-executed, and a shape either of them does not recognise produces a
#: complete analysis that the run then cannot use.
ANSWER_CALLS = frozenset({"save_result", "save_number"})


def _saves_the_answer(code: str) -> bool:
    """Whether this code cell is the one that produces the run's answer.

    Only that cell is gated. An analysis is written across several cells -- load a layer, look
    at it, join it, then score it -- and most of them have no business binding a choice. Gating
    all of them fires on the intermediate work and teaches the agent to paste every binding into
    every cell, which is both noise and a step it did not need to spend.

    ``Workspace.result_meta`` cannot answer this: it returns a default mapping rather than
    ``None`` when no result exists, so testing it for ``None`` gates every cell in the run. That
    was the first version of this check, and a live run spent two steps rediscovering it.
    """
    # Parse rather than search. A substring match counts a mention in a comment or a string
    # ("remember to call save_result") as a call, and misses nothing only by luck. This decides
    # which cell the sweep replays, and picking the wrong one is not a small error: a run in
    # which every one of 729 configurations failed traced back to selecting a cell that had not
    # produced the answer.
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name in ANSWER_CALLS:
            return True
    return False


def _saved_stamp(directory: Path) -> tuple[int, int, str] | None:
    """When, and with what, the answer's description was last written; ``None`` with no answer.

    Both save calls write ``result.csv`` and then ``result_meta.json``, so the description is
    the last thing a save writes, and a stamp of it that changed across a call means the call
    saved an answer. Whether the code merely calls a save function says nothing about that: a
    cell can fail inside the call, or before it.
    """
    meta = Path(directory) / "result_meta.json"
    if not (meta.is_file() and (Path(directory) / "result.csv").is_file()):
        return None
    data = meta.read_bytes()
    stat = meta.stat()
    return stat.st_mtime_ns, stat.st_size, hashlib.sha256(data).hexdigest()


def _why_not_saved(result: Any) -> str:
    """What the cell that should have saved the answer said instead, for the agent to read."""
    if not isinstance(result, dict):
        return "the cell returned nothing readable"
    if result.get("timed_out"):
        return "the cell ran out of time before it saved anything"
    if not result.get("ok"):
        error = str(result.get("stderr") or "").strip() or str(result.get("stdout") or "").strip()
        return error[-1500:] or f"the cell exited with return code {result.get('returncode')}"
    return "the cell ran without an error, but no save call in it was reached"


def _unbound_choices(manifest: Manifest, code: str) -> list[Choice]:
    """Recorded choices with alternatives that the analysis code never reads.

    Every recorded choice is enforced, not only the ones a person settled. Exempting the
    agent's own choices is tempting -- some describe an acquisition decision, which source
    answered a question, with no analysis variable to bind -- and it is too generous. A choice
    recorded with two real alternatives and then hard-coded produces a sensitivity analysis in
    which every configuration re-runs byte-identical code and every reported effect is zero,
    which is indistinguishable from a decision that genuinely did not matter.

    The contract is now the plain reading of what recording a choice means: **if you say it could
    have gone differently, the code has to let it go differently.** A decision with no analysis
    variable behind it should be a note, not a choice with alternatives.

    Enforcement stays cheap to satisfy and cheap to fail. The refusal does not clear the staged
    result, so the worst case is the behaviour before this existed -- the run completes and
    ``verify.inert_choices`` reports the unbound choice as blocking -- and the best case is a
    rebind that costs one step.
    """
    bound = set(_BOUND_CHOICE.findall(code))
    return [
        choice
        for choice in manifest.choices
        if choice.alternatives and choice.name not in bound
    ]


def build_tools(
    *,
    workspace: Workspace,
    manifest: Manifest,
    sandbox: ExecutionSandbox,
    runtime: AgentRuntime,
    repair: bool = True,
    answerer: Any = None,
    preflight: Preflight | None = None,
    state: dict[str, str] | None = None,
    arm: str = "beacon",
    evidence: dict[str, Any] | None = None,
    ask_user: bool = False,
    context: AnalystState | None = None,
) -> list[ToolSpec]:
    """Assemble the analyst's tool belt.

    Rich rather than minimal, deliberately. A smaller surface would put less in the model's
    context, but context economy is not what this system optimises for, and every capability
    left out of the belt is one the agent has to reconstruct in generated code from a worse
    starting point. ``run_code`` sits beside the belt rather than replacing it: the belt raises
    the floor, generated code removes the ceiling.

    ``repair`` wires the model back into its own failures, which is what makes ``run_code``
    cover the "debug" in *write, execute and debug* rather than only the first two.

    ``state`` is shared with the caller: ``saved_code`` is the last cell that actually saved a
    result, and ``unsaved`` is set, to what the cell said, while the last cell that tried to save
    one did not.

    ``arm="plain"`` builds the belt of the plain-agent arm: the same tools to find, look at and
    compute with data, and none of the five that carry BEACON's procedures (``readings``,
    ``take_reading``, ``record_choice``, ``ask_person`` and ``declare_open_questions``).
    ``run_code`` keeps its repair loop and loses the preflight gate and the refusal of an unbound
    choice, since there is nothing to declare and no choice to bind. It still notes whether a
    cell saved a result, which is what the reminder before a run ends with no answer reads.
    ``arm="plain_evidence"`` builds the same belt.

    ``evidence`` is a run's checked evidence file. In the BEACON arm it gives ``record_choice``
    its two tagging fields; without it the belt is as it always was. The plain belt has no
    ``record_choice`` to give them to, and ignores it.

    ``ask_user=True`` adds the one tool the clarification arm has over the plain belt: a question
    to a person in free text, answered by ``answerer``. It is for the plain arms only; BEACON's
    way to ask is ``ask_person``.

    ``context`` supplies the state the tools share (:class:`AnalystState`) in place of
    ``preflight`` and ``state``, so that a caller holding it can save it and put it back.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {', '.join(ARMS)}; got {arm!r}")
    if ask_user and arm not in PLAIN_ARMS:
        raise ValueError("ask_user is the plain arm's way to ask; the BEACON arm has ask_person")
    if context is not None:
        if preflight is not None or state is not None:
            raise ValueError("pass a context, or preflight and state, not both")
        preflight, state = context.preflight, context.saved
    context = context if context is not None else AnalystState(
        preflight=preflight if preflight is not None else Preflight(),
        saved=state if state is not None else {},
    )
    preflight = context.preflight
    #: The last code that saved a result, so record_choice can check a late choice
    #: against it. Shared between the two tools rather than recomputed.
    state = context.saved
    #: The data-handling notes already written, so a cell run several times does not repeat
    #: itself in the record.
    noted = context.noted
    run_code = make_run_code_tool(
        sandbox=sandbox,
        manifest=manifest,
        repair=runtime.make_repair() if repair else None,
    )
    def _run_guarded(payload: dict[str, Any]) -> Any:
        """Refuse before the analysis, then check what the analysis actually bound.

        The pre-check is the preflight gate: no code runs until the open questions have been
        declared and asked. The post-check is the other half, and it exists because a run can
        satisfy every gate and still produce an answer nobody can vary.

        Observed on the first live facility run: the agent asked two questions, a person
        answered both, and the analysis then hard-coded the answers instead of reading them
        through ``beacon_ws.choice``. The result was correct and the alternatives were
        unreplayable, so the sweep varied five choices across 243 configurations, every one
        produced an identical answer, and the decomposition reported 0.0000 for everything --
        which reads as an unusually robust result rather than a disconnected one.

        The refusal does not clear the staged result. If the agent cannot or will not rebind,
        the run still has an answer, and ``verify.inert_choices`` reports the unbound choice as
        a blocking finding. Failing closed here would trade a real answer for no answer at all,
        on a step budget that recovery from a flaky service can already exhaust.

        The refusal is for a cell that ran and saved a result, and says that result is kept. A
        cell that calls a save function and saved nothing, because it failed or never reached
        the call, gets its own result back unchanged, with the unbound choices as a note for its
        next attempt. Refusing it told the agent its result was kept when there was none, and a
        live run believed it, wrote its summary and ended with no answer.
        """
        preflight.require_ready()
        before = _saved_stamp(workspace.directory)
        result = run_code.handler(payload)
        code = payload.get("code") or ""
        tries_to_save = _saves_the_answer(code)
        saved = (
            tries_to_save
            and isinstance(result, dict)
            and bool(result.get("ok"))
            and _saved_stamp(workspace.directory) not in (None, before)
        )
        if saved:
            state["saved_code"] = code
            state.pop("unsaved", None)
        elif tries_to_save:
            state["unsaved"] = _why_not_saved(result)
        advice = _literal_advice(result, code)
        if advice and isinstance(result, dict):
            earlier = result.get("note")
            result = {**result, "note": f"{earlier}\n\n{advice}" if earlier else advice}
        unbound = _unbound_choices(manifest, code) if tries_to_save else []
        if not unbound:
            return result
        named = ", ".join(repr(c.name) for c in unbound)
        lines = "\n".join(
            f"    {c.name} = beacon_ws.choice({c.name!r}, {c.taken!r})" for c in unbound
        )
        if not saved:
            note = (
                "This cell did not save a result, so nothing from it was kept. When you run it "
                f"again, also read {named}: each was recorded with alternatives, so the code must "
                f"read it rather than hard-code it.\n{lines}"
            )
            if isinstance(result, dict):
                earlier = result.get("note")
                result = {**result, "note": f"{earlier}\n\n{note}" if earlier else note}
            return result
        message = (
            f"the analysis saved a result without reading {named}. Each was recorded with "
            "alternatives, so the code must read it rather than hard-code it -- otherwise "
            "the run cannot show what the other options would have done.\n\n"
            f"Bind each one and re-run:\n{lines}\n\n"
            "Use the variable everywhere that value appears. The result you just saved is "
            "kept, so this costs a rewrite and not the analysis. Keep these names, and keep "
            "the choices: withdrawing one removes a decision the run should report. If you "
            "think one is not really discretionary, bind it anyway and say so in its "
            "rationale."
        )
        # The cell ran and its answer stands, so what ran goes with the refusal: the replay
        # and the rebuild select the cell that produced the delivered answer, and this is it.
        raise ToolError(f"{message}\n\n{advice}" if advice else message, ran=result)

    def _literal_advice(result: Any, code: str) -> str:
        """Note each missing-data or filtering literal in the answer cell; never refuse it.

        Only the cell that saves the answer is scanned, and only when it ran: it is the cell
        the sweep replays, so it is the only place a recorded choice can be varied. The code
        scanned is the code that actually ran, which differs from the agent's when the repair
        loop rewrote it. The call stays a success, so the replay keeps the delivered cell; each
        literal is written to the run's notes once, and those left in the delivered code are
        listed by the review.
        """
        ran = result.get("source") if isinstance(result, dict) else None
        ran = ran if isinstance(ran, str) and ran.strip() else code
        if not (isinstance(result, dict) and result.get("ok")) or not _saves_the_answer(ran):
            return ""
        found = data_handling.scan(ran)
        for flag, reason in found.structural:
            if ("structural", *flag.key, reason) not in noted:
                noted.add(("structural", *flag.key, reason))
                manifest.note(
                    f"data handling: line {flag.line} `{flag.text}` is kept as structural: "
                    f"{reason}"
                )
        for flag in found.flagged:
            if ("flagged", *flag.key) not in noted:
                noted.add(("flagged", *flag.key))
                manifest.note(
                    f"data handling: {flag.describe()}; not recorded as a choice or marked "
                    "structural, so the sweep cannot vary it."
                )
        return data_handling.note_for(found.flagged) if found.flagged else ""

    guarded = ToolSpec(
        name=run_code.name,
        description=run_code.description,
        input_schema=run_code.input_schema,
        handler=_run_guarded,
    )

    if arm in PLAIN_ARMS:

        def _run_plain(payload: dict[str, Any]) -> Any:
            """Run the cell and note whether it saved the answer; gate and refuse nothing."""
            before = _saved_stamp(workspace.directory)
            result = run_code.handler(payload)
            code = payload.get("code") or ""
            if _saves_the_answer(code):
                if (
                    isinstance(result, dict)
                    and bool(result.get("ok"))
                    and _saved_stamp(workspace.directory) not in (None, before)
                ):
                    state["saved_code"] = code
                    state.pop("unsaved", None)
                else:
                    state["unsaved"] = _why_not_saved(result)
            return result

        return [
            make_list_sources_tool(manifest),
            make_describe_source_tool(manifest),
            make_resolve_region_tool(manifest=manifest),
            make_fetch_tool(workspace, manifest),
            make_inspect_tool(workspace),
            ToolSpec(
                name=run_code.name,
                description=run_code.description,
                input_schema=run_code.input_schema,
                handler=_run_plain,
            ),
            *([make_ask_user_tool(manifest, answerer=answerer)] if ask_user else []),
        ]

    return [
        make_list_sources_tool(manifest),
        make_describe_source_tool(manifest),
        make_readings_tool(),
        make_take_reading_tool(manifest=manifest, stage=STAGE),
        make_resolve_region_tool(manifest=manifest),
        make_fetch_tool(workspace, manifest),
        make_inspect_tool(workspace),
        guarded,
        _guard_late_choices(
            make_record_choice_tool(
                manifest=manifest, stage=STAGE, **({"evidence": evidence} if evidence else {})
            ),
            state,
        ),
        make_ask_person_tool(
            manifest, answerer=answerer, preflight=preflight, ask_state=context.asked
        ),
        make_declare_tool(preflight, manifest),
    ]


@dataclass
class PreparedAnalyst:
    """Everything an analyst loop needs before the runtime is started, and after it ends.

    Split from :func:`run_analyst` so that a harness which runs the loop in pieces -- to a point
    and no further, or on from a saved point -- builds the belt, the prompt and the state exactly
    as a whole run does (:mod:`beacon.agent.fork`).
    """

    system: str
    tools: list[ToolSpec]
    before_end: Callable[[], str | None]
    context: AnalystState
    arm: str
    evidence: dict[str, Any] | None
    tagging: bool

    def control(
        self,
        *,
        code_point: bool = False,
        on_point: Callable[[Any], Any] | None = None,
    ) -> RunControl:
        """The runtime's hooks for this belt: its question tools, and its state to keep."""
        return RunControl(
            question_tools=frozenset({"ask_person", "ask_user"}),
            code_point=code_point,
            on_point=on_point,
            save_state=self.context.to_dict,
            restore_state=self.context.restore,
        )


def prepare_analyst(
    *,
    runtime: AgentRuntime,
    manifest: Manifest,
    workspace: Workspace,
    sandbox: ExecutionSandbox,
    repair: bool = True,
    answerer: Any = None,
    preflight: Preflight | None = None,
    arm: str = "beacon",
    evidence: dict[str, Any] | None = None,
    ask_user: bool = False,
    context: AnalystState | None = None,
) -> PreparedAnalyst:
    """Validate the arm, build the belt and the system prompt, and the reminder before a run ends."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {', '.join(ARMS)}; got {arm!r}")
    if arm == "plain_evidence" and not evidence:
        raise ValueError("arm plain_evidence needs an evidence file; none was given")
    if arm == "plain" and evidence:
        raise ValueError("arm plain is shown no evidence; use plain_evidence or beacon")
    if context is None:
        context = AnalystState(preflight=preflight if preflight is not None else Preflight())
    elif preflight is not None:
        raise ValueError("pass a context, or a preflight, not both")
    state = context.saved
    tools = build_tools(
        workspace=workspace,
        manifest=manifest,
        sandbox=sandbox,
        runtime=runtime,
        repair=repair,
        answerer=answerer,
        arm=arm,
        evidence=evidence,
        ask_user=ask_user,
        context=context,
    )
    reminded = context.reminded
    #: The families the agent was reminded of, once. Only the BEACON arm tags choices.
    tag_reminded = context.tag_reminded
    tagging = bool(evidence) and arm == "beacon"

    def before_end() -> str | None:
        """One more turn, once, for a run about to end with no answer after a save failed.

        A model that misreads a failed save as a kept result writes its summary and stops, and
        the run ends with nothing to deliver. Told plainly, once, it can fix the cell.
        """
        why = state.get("unsaved")
        if not (reminded or why is None or _saved_stamp(workspace.directory) is not None):
            reminded.append(True)
            manifest.note(
                "analyst: the loop was ending with no saved result; the agent was told once"
            )
            return (
                "No result was saved, so this run has no answer yet. The last cell that called "
                "save_result or save_number did not save one. What it said:\n\n"
                f"{why}\n\n"
                "Fix that cell and run it again. If the run ends now, it ends without an answer."
            )
        # The second reminder, for a BEACON run with an evidence file, once: a family of the
        # evidence that no recorded choice is tagged with. Only when there is an answer to tag.
        if tagging and not tag_reminded and _saved_stamp(workspace.directory) is not None:
            missing = evidence_module.untagged_families(evidence, manifest.choices)
            if missing:
                tag_reminded.append(True)
                manifest.note(
                    "analyst: the loop was ending with no choice tagged with "
                    f"{', '.join(missing)}; the agent was told once"
                )
                return evidence_module.reminder_text(evidence, missing)
        return None

    if arm in PLAIN_ARMS:
        system = PLAIN_ASK_SYSTEM if ask_user else PLAIN_SYSTEM
    else:
        system = SYSTEM
    if evidence:
        system = evidence_module.compose_system(
            system, evidence_module.render_evidence(evidence), checklist=arm == "beacon"
        )
    return PreparedAnalyst(
        system=system, tools=tools, before_end=before_end, context=context, arm=arm,
        evidence=evidence, tagging=tagging,
    )


def conclude_analyst(
    prepared: PreparedAnalyst,
    result: AgentResult,
    *,
    manifest: Manifest,
    workspace: Workspace,
) -> AnalystRun:
    """Turn the loop's result into a ranking, or raise :class:`AnalysisFailed` saying why not."""
    evidence = prepared.evidence
    if prepared.tagging:
        left = evidence_module.untagged_families(evidence, manifest.choices)
        if left:
            manifest.note(
                "evidence: no recorded choice is tagged with "
                f"{', '.join(left)}"
                + ("; the agent was reminded once" if prepared.context.tag_reminded else "")
            )
    # A person's words that were never bound are said so in the record, not left as a choice
    # that looks settled. The analysis cannot have read them.
    for name, waiting in prepared.context.asked.pending.items():
        manifest.note(
            f"ask_person: {name!r} -- a person answered {waiting['said']!r} and the agent never "
            "bound it to an alternative, so the analysis did not use it; the recommendation "
            f"{waiting['recommended']!r} is only what the record holds."
        )

    if result.refused:
        raise AnalysisFailed(
            f"{STAGE}: the model refused the request "
            f"(category: {result.refusal_category or 'unspecified'}), so no analysis was run.",
            result=result,
            manifest=manifest,
        )

    try:
        ranking = workspace.read_result()
    except FileNotFoundError as exc:
        cap = (
            " The loop hit its step cap, so it may simply have run out of room before "
            "finishing; a higher max_steps is the first thing to try."
            if result.hit_step_cap
            else ""
        )
        raise AnalysisFailed(
            f"{STAGE}: the loop ended after {result.steps} step(s) without saving a ranking.{cap} "
            f"Underlying error: {exc}",
            result=result,
            manifest=manifest,
        ) from exc

    return AnalystRun(
        ranking=ranking,
        result=result,
        workspace=workspace,
        manifest=manifest,
        result_meta=dict(workspace.result_meta()),
    )


def run_analyst(
    *,
    prompt: str,
    runtime: AgentRuntime,
    manifest: Manifest,
    workspace: Workspace,
    sandbox: ExecutionSandbox,
    repair: bool = True,
    answerer: Any = None,
    preflight: Preflight | None = None,
    arm: str = "beacon",
    evidence: dict[str, Any] | None = None,
    ask_user: bool = False,
    statement: str | Callable[[], str] | None = None,
    context: AnalystState | None = None,
) -> AnalystRun:
    """Run the analyst loop against ``prompt`` and return the ranking it produced, or raise.

    ``arm="plain"`` runs the plain-agent arm: ``PLAIN_SYSTEM`` and the belt ``build_tools``
    builds for it. The runtime, the sandbox, the workspace, the step cap and the reminder before
    a run ends with no answer are the same in both arms.

    ``ask_user=True`` (plain arms) is the clarification arm: the plain belt with one more tool, a
    free-text question to a person answered by ``answerer``, and ``PLAIN_ASK_SYSTEM`` in place of
    ``PLAIN_SYSTEM``.

    ``statement`` is off by default. Given, it is put to the agent as a message from the person
    it works for when the agent first tries to run a cell having asked nothing: the cell is held,
    not run, and the statement arrives in the same user turn as the notice that it was held. A
    callable is asked for the text when that happens.

    ``evidence`` is the run's evidence file, read and checked
    (:func:`beacon.agent.evidence.load_evidence`). ``arm="plain_evidence"`` requires it: it runs
    the plain agent with ``PLAIN_SYSTEM`` followed by the rendered block. The BEACON arm given it
    appends the same block and then the decision checklist to ``SYSTEM``, tags choices with
    families, and is reminded once, before it ends, of any family no choice is tagged with. The
    plain arm refuses it, since it would be shown nothing. Without ``evidence`` the prompt, the
    belt and the reminders are exactly what they were.

    ``workspace`` and ``sandbox`` must share a working directory: the workspace stages layers
    into it and the sandbox executes generated code inside it, and if they diverge the agent's
    code finds no data while every tool reports success. The caller owns both, so that the
    directory's lifetime is visible at the call site rather than hidden here.

    Raises :class:`AnalysisFailed` when the loop ends without a saved ranking, including when
    it ends by hitting the step cap or by refusing. Each of those is a different failure and the
    message says which, because "no ranking" alone does not tell a reader whether the agent ran
    out of room, declined, or simply forgot to save.
    """
    prepared = prepare_analyst(
        runtime=runtime, manifest=manifest, workspace=workspace, sandbox=sandbox, repair=repair,
        answerer=answerer, preflight=preflight, arm=arm, evidence=evidence, ask_user=ask_user,
        context=context,
    )
    on_point = None
    if statement is not None:

        def on_point(point: Any) -> Any:
            if point.kind != "code":
                return None
            return Inject(statement() if callable(statement) else statement)

    result = runtime.run(
        system=prepared.system,
        prompt=prompt,
        tools=prepared.tools,
        before_end=prepared.before_end,
        control=prepared.control(code_point=statement is not None, on_point=on_point),
    )
    return conclude_analyst(prepared, result, manifest=manifest, workspace=workspace)
