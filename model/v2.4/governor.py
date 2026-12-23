"""Cooperative training gate. Samples locally without modifying system settings."""
import ctypes as c
import math
from pathlib import Path
import time


def native_sample():
    lib = c.CDLL(str(Path(__file__).resolve().parent.parent / 'axiom13' / 'native' / 'Bridge.dylib'))
    read = lib.ax_sample
    read.argtypes = [c.POINTER(c.c_double)]
    read.restype = c.c_int32

    def sample():
        load = c.c_double()
        flags = read(c.byref(load))
        if flags < 0 or not math.isfinite(load.value) or load.value < 0:
            raise OSError('Missing pressure or load reading')
        return flags, load.value
    return sample


class Governor:
    """Pause at safe step boundaries. Resume after three healthy samples."""
    def __init__(self, timeout=60, *, sample=None, clock=time.monotonic, sleep=time.sleep):
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError('Use a finite nonnegative timeout')
        self.clock, self.sleep, self.timeout = clock, sleep, timeout
        self.next_poll = -math.inf
        self.held = False
        self.good = 0
        self.pauses = 0
        self.state = {}
        self.exit_reason = ''
        try:
            self.sample = sample or native_sample()
        except (AttributeError, OSError):
            self.sample = None

    def _poll(self):
        now = self.clock()
        if now < self.next_poll:
            return
        self.next_poll = now + 1
        try:
            if self.sample is None:
                raise OSError('Native bridge missing. Run sh native/build.sh')
            flags, load = self.sample()
        except OSError as exc:
            self.state = dict(available=False, paused=True, reasons=[str(exc)])
            return
        thermal = ('nominal', 'fair', 'serious', 'critical')[flags & 3]
        reasons = []
        if flags & 3 >= 2:
            reasons.append('thermal')
        for bit, label in ((4, 'low_power'), (8, 'memory_pressure'), (16, 'metal_budget')):
            if flags & bit:
                reasons.append(label)
        # Load includes the trainer. Allow short bursts and use a lower release threshold.
        if load >= (0.90 if self.held else 1.15):
            reasons.append('load')
        if reasons:
            self.pauses += int(not self.held)
            self.held = True
            self.good = 0
        elif self.held:
            self.good += 1
            self.held = self.good < 3
            if self.held:
                reasons.append('recovering')
        self.state = dict(available=True, thermal=thermal, load_per_cpu=round(load, 3),
                          low_power=bool(flags & 4), memory_pressure=bool(flags & 8),
                          metal_budget_high=bool(flags & 16), metal_available=not bool(flags & 32),
                          paused=self.held, reasons=reasons)

    def status(self):
        self._poll()
        return dict(self.state, pauses=self.pauses, exit_reason=self.exit_reason)

    def wait(self, stop):
        self.exit_reason = ''
        deadline = self.clock() + self.timeout
        while not stop():
            self._poll()
            if not self.state['available']:
                self.exit_reason = 'unavailable'
                return False
            if not self.held:
                return True
            remaining = deadline - self.clock()
            if remaining <= 0:
                self.exit_reason = 'timeout'
                return False
            self.sleep(min(remaining, 0.25))
        self.exit_reason = 'stopped'
        return False
