def safe_divide(a, b, default=0.0):
    """Divide a by b, returning default if b is zero."""
    if b == 0.0:
        return default
    return a / b
