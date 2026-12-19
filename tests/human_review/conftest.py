from __future__ import annotations

from tests.human_review.review_fixtures import contradictory_termination_state


def ambiguous_state():
    state, finding_a, _finding_b = contradictory_termination_state()
    return state, finding_a, None
