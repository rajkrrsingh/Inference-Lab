from dataclasses import dataclass


@dataclass(frozen=True, slots=True, repr=False)
class ModalCredentials:
    """A visitor's Modal token. Lives only for the duration of one request (or one launch task).

    `repr`/`str` are masked so an accidental `logger.info("%s", creds)` or a traceback
    that formats locals cannot leak the secret.
    """

    token_id: str
    token_secret: str

    def __repr__(self) -> str:
        return "ModalCredentials(***)"

    def redact(self, text: str) -> str:
        """Scrub both token values from any text before it is shown or logged."""
        for secret in (self.token_secret, self.token_id):
            if secret:
                text = text.replace(secret, "***")
        return text
