"""Optional English reply filter. The frozen v10 form remains the default."""

from __future__ import annotations

import re
from collections.abc import Callable

from llmguard.agent import validate_request
from llmguard.amount_reply import Advice
from llmguard.form_session import FormLedger
from llmguard.utterance import mask, normalize

# Restrict the exception to one affirmative, current, first-person choice.
# Do not remove a participle from arbitrary clauses, quotes or past events.
_PRESENT = re.compile(
    r"(?P<choice>I (?:want|would like|have made my choice and want) "
    r"[0-9]{1,6}(?:\.[0-9]{1,2})? yuan) "
    r"(?:to be )?(?:refunded|returned)(?: now| please)?[.!]?",
    re.ASCII | re.IGNORECASE,
)


class PresentAmountLedger(FormLedger):
    """Apply the exception before checking the amount, never before confirming a grant.

    The form deduplicates equivalent requests by the complete choice clause.
    The reader still sees the actual masked customer text, including the verb.
    """

    def review_amount(self, tid: str, reply: str, reader: Callable[[str], bool]) -> Advice:
        validate_request(reply)
        match = _PRESENT.fullmatch(reply)
        if match is None:
            return super().review_amount(tid, reply, reader)
        return super().review_amount(tid, match["choice"], lambda _: reader(mask(normalize(reply))))
