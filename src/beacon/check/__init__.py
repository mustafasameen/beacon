"""The checks a run is graded by, which nothing the agent holds can reach.

Separated from :mod:`beacon.agent` on purpose. The critic reads the record and the outputs
rather than the reasoning that produced them, and the gate routes on a measured effect rather
than on the model's confidence; both would be weaker if the thing being graded could call them.
"""
