# Contested words, and the readings this system will accept

A request asking for the most vulnerable places names an argument, not a quantity. Each file here
holds the competing readings of one such word, so the analysis picks from readings a domain
expert wrote down rather than one it invented, records which it took, and re-runs under the
others.

One file per term, named for the term. Adding a term is adding a file.

```toml
[[reading]]
id = "svi_overall"                       # what the run records; letters, digits, underscores
statement = "One sentence: what the word means under this reading."
columns = ["RPL_THEMES"]                 # the data it is computed from, or:
operation = "non_domination"             # how it combines goals already chosen
source = "Where the reading comes from." # optional
note = "Anything a reader needs."        # optional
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
