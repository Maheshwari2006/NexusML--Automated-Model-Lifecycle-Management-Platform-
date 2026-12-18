"""Domain errors. Each carries an HTTP status so the API layer can map it directly."""


class NexusError(Exception):
    status = 400
    code = "error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class NotFoundError(NexusError):
    status = 404
    code = "not_found"


class ConflictError(NexusError):
    status = 409
    code = "conflict"


class ValidationFailure(NexusError):
    status = 422
    code = "validation_error"


class DataValidationError(ValidationFailure):
    code = "data_validation_error"


class AuthError(NexusError):
    status = 401
    code = "unauthorized"


class AdminDisabledError(NexusError):
    status = 503
    code = "admin_disabled"


class PromotionError(NexusError):
    status = 500
    code = "promotion_failed"
