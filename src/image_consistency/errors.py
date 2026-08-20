class ImageConsistencyError(Exception):
    """Base class for expected operational errors."""


class ImageDecodeError(ImageConsistencyError):
    """Raised when an image cannot be decoded safely."""


class ImageLimitError(ImageConsistencyError):
    """Raised when an image exceeds configured limits."""


class AnimationPolicyError(ImageConsistencyError):
    """Raised when an animated or multi-frame image violates frame policy."""


class SizeMismatchError(ImageConsistencyError):
    """Raised when canonical dimensions differ under strict size policy."""


class ModelValidationError(ImageConsistencyError):
    """Raised when a probability model or training dataset is invalid."""


class SSCDDependencyError(ImageConsistencyError):
    """Raised when the optional PyTorch runtime is unavailable."""


class SSCDModelError(ImageConsistencyError):
    """Raised when the SSCD model cannot be downloaded, verified or loaded."""
