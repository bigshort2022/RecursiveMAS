"""The guide's structured error, in a leaf module so state, Steps and variants can share it."""


class StateError(Exception):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
