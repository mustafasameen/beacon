# Contested words, and the readings this system will accept

A request asking for the most vulnerable places names an argument, not a quantity. Each file here
holds the competing readings of one such word, so the analysis picks from readings a domain
expert wrote down rather than one it invented, records which it took, and re-runs under the
others.

One file per canonical term, named for the term. Adding a construct is adding a file. When a
request commonly uses another grammatical form or phrase (for example `fair` for `equity` or
`capacity to recover` for `recovery`), also map that surface form in `knowledge.TERM_ALIASES`;
do not duplicate the TOML under every synonym.

```toml
[[reading]]
id = "svi_overall"                       # what the run records; letters, digits, underscores
statement = "One sentence: what the word means under this reading."
columns = ["RPL_THEMES"]                 # the data it is computed from, or:
operation = "non_domination"             # how it combines goals already chosen
source = "Where the reading comes from." # optional
note = "Anything a reader needs."        # optional
citations = [                             # literature or official documentation
  "https://doi.org/10.xxxx/example",
]
```

**Two readings minimum.** A term with one reading is a definition handed down, not a choice, and
it would be recorded with no alternatives. The loader rejects it.

**Readings, never answers.** A reading says what a word will be taken to mean and which columns
carry it. It does not say which reading is right, carries no computed figure, and does not
anticipate what the analysis will find. Anything that settles the question rather than posing it
belongs somewhere else.

**A reading has to be actionable.** Most name the `columns` they are computed from. Some name an
`operation` instead, because they say how to combine goals the analysis already chose rather than
what to measure. One or the other is required; a reading with neither is an opinion.

**Cite the reading, not only the dataset.** A shipped reading carries at least one stable URL or
DOI supporting that interpretation. `source` says in plain language what the provenance is;
`citations` lets the run and report point to the exact literature or official documentation.

## A reading documented but not offered

FEMA National Risk Index Community Resilience (`RESL_SCORE`) is a real reading of capacity to
recover, with FEMA's technical documentation and Cutter's baseline-resilience lineage behind it
(doi:10.1016/j.gloenvcha.2014.08.005). It is not in `recovery.toml`, for a mechanical reason:
FEMA computes it at county level and assigns the parent county's value to every tract, so within
one county it is a constant. Every request in the evaluation set is a single-county request, and
whichever reading a run takes, the others are recorded and replayed as alternatives -- a
constant-valued alternative produces an arbitrarily tie-broken ranking, and its measured movement
would be an artifact of undefined ordering rather than a real disagreement between readings.
Offer it again when a request spans counties, where it is the right reading.
