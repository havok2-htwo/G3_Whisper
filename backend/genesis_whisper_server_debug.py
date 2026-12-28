"""Error texts of this service, normal log against debug.log (switch: g3_debug.py, GET/PUT /api/admin/debug)."""

from __future__ import annotations

import traceback

from . import g3_debug


def describe_error(exc: BaseException) -> str:
    """Type and place of an error, for the normal log and for the lists the admin page shows.

    The text of an exception may quote the request (a word of the transcript, a file name). The full text with its
    traceback goes to debug.log, only while debug is on. Errors of a model load keep their text: no request data is
    involved there, and without the text a failed load cannot be repaired."""

    if g3_debug.is_on():
        g3_debug.write("error", text="".join(traceback.format_exception(exc)))
    return g3_debug.describe(exc)


__all__ = ["describe_error"]
