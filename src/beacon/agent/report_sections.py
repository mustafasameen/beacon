"""The headings of the sections a run's report writes itself.

The report writer uses these, and anything that reads a report by its sections reads them from
here, so the two cannot drift apart. Every other ``## `` heading before the reliability review is
one of the agent's own sections, under the heading it gave it.
"""

from __future__ import annotations

AGENT_DID = "What the agent did"
DATA_CHOSEN = "Which data it chose, and what it passed over"
CHOICES_COST = "The choices it made, and what each cost"
WEIGHTING = "What the weighting decides"
SERVES = "Who the answer serves"
STABILITY = "How stable the answer is"
FIGURES = "Figures"
NOT_PRODUCED = "Outputs that could not be produced"
PUT_TO_A_PERSON = "What was put to a person, and what they said"
RELIABILITY_REVIEW = "Reliability review"

#: Every section the report writes itself before the reliability review, in its order.
SYSTEM_SECTIONS = (
    AGENT_DID, DATA_CHOSEN, CHOICES_COST, WEIGHTING, SERVES, STABILITY, FIGURES, NOT_PRODUCED,
    PUT_TO_A_PERSON,
)

#: The sections that say how the recorded choices behaved: what each moved and cost, what the
#: weighting decides, whom the answer serves, how stable it is, and what was put to a person.
CHOICE_BEHAVIOUR = (CHOICES_COST, WEIGHTING, SERVES, STABILITY, PUT_TO_A_PERSON)
