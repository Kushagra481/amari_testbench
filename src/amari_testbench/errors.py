"""Exceptions raised for problems the user can fix."""


class TestbenchError(Exception):
    """Base class. The CLI prints these without a traceback."""

    # The name starts with "Test", so tell pytest not to collect it.
    __test__ = False


class InputError(TestbenchError):
    """An input file is missing, malformed or physically impossible."""


class ConfigError(TestbenchError):
    """The configuration contains an unknown key or an invalid value."""


class ComparisonError(TestbenchError):
    """Runs cannot be compared fairly with one another."""
