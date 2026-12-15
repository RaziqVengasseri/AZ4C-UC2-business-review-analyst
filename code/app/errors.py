"""The two kinds of expected failure. Anything else is a technical error (run_status "failed")."""


class DataNotHeld(Exception):
    """The question needs data the pack does not hold (RS5). The message names what is missing."""


class BadRequest(Exception):
    """A tool was called with something it cannot use, e.g. an unknown region name."""
