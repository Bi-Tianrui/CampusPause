"""Check-only stand-in for the dialogue model. The live app uses DeepSeek."""

from .intent import understand


class PracticeProvider:
    """Keeps automated checks runnable without a key. It is not a user-facing mode."""

    practice = True

    def attempt(self, stage, meta, function):
        try:
            return function()
        except Exception:
            meta["issues"].append(dict(stage=stage, reason="unavailable"))
            return None

    def score(self, question, context, meta):
        return None

    def route(self, question, context, local, meta):
        return None

    def compose(self, turn, meta):
        return None

    def understand(self, question, facts, now):
        return understand(question, facts, now)
