"""Expected, user-explainable tool failures.

Anything NOT derived from ToolError is a bug; the registry reports it as a generic
`internal_error` and never forwards its message to the model.
"""


class ToolError(Exception):
    code = "tool_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(ToolError):
    code = "not_found"
