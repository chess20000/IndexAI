"""Track actual PSP button edges for pulses and persistent combat inputs."""


class CombatButtons:
    def __init__(self):
        self.held = frozenset()
        self._latched = frozenset()
        self._pulse = frozenset()

    @property
    def pulse_active(self):
        return bool(self._pulse)

    def issue(self, action, set_buttons):
        if isinstance(action, tuple):
            return self._apply(frozenset(action), frozenset(), set_buttons)
        latched = (self._latched | frozenset(action.press)).difference(action.release)
        pulse = frozenset(action.pulse) - latched
        return self._apply(pulse, latched, set_buttons)

    def release_pulse(self, set_buttons):
        return self._apply(frozenset(), self._latched, set_buttons)

    def clear(self, set_buttons):
        return self._apply(frozenset(), frozenset(), set_buttons)

    def _apply(self, pulse, latched, set_buttons):
        held = pulse | latched
        if held != self.held:
            set_buttons({button: button in held for button in self.held ^ held})
        self.held, self._pulse, self._latched = held, pulse, latched
        return held
