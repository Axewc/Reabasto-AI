"""Service-level errors. The app factory maps each one to an HTTP status."""


class ServiceError(Exception):
    """Base class; `message` is user-facing (Spanish)."""

    status_code = 400

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFoundError(ServiceError):
    status_code = 404


class ConflictError(ServiceError):
    status_code = 409


class InvalidRequestError(ServiceError):
    status_code = 422


class IntegrationUnavailableError(ServiceError):
    """A production port (model, policy, LLM) is not wired in this build yet."""

    status_code = 503
