"""MaixCAM Pro. The USB connection and the ESP32 are not control inputs."""
import os
import time
from maix import pwm, pinmap, err
from tracking import CENTER, allowed

PINS = (('A19', 7), ('A18', 6))   # logical pan, tilt


class Gimbal:
    def __init__(self):
        self.channels = []
        self.values = [CENTER, CENTER]

    def start(self, initial=(CENTER, CENTER)):
        if len(initial) != 2 or any(not allowed(i, v)
                                    for i, v in enumerate(initial)):
            raise ValueError('invalid initial pulses')
        if self.channels:
            raise RuntimeError('already started')
        paths = ['/sys/class/pwm/pwmchip4/pwm%d/' % (ch-4) for _, ch in PINS]
        if any(os.path.exists(p) for p in paths):
            raise RuntimeError('PWM6/7 busy')
        try:
            for i,(pin, ch) in enumerate(PINS):
                err.check_raise(pinmap.set_pin_function(pin, 'PWM%d' % ch), 'pin mapping')
                out = pwm.PWM(ch, freq=50, duty=7.5, enable=False)
                self.channels.append(out)
                if out.duty_val(initial[i] * 1000) < 0:
                    raise RuntimeError('cannot set initial pulse')
                with open(paths[i] + 'duty_cycle') as fd:
                    if int(fd.read()) != initial[i] * 1000:
                        raise RuntimeError('incorrect PWM initial pulse')
            for ch in self.channels:
                err.check_raise(ch.enable(), 'PWM enable')
                time.sleep(.12)
            self.values[:] = initial
        except BaseException:
            self.close()
            raise

    def write(self, values):
        if len(self.channels) != 2:
            raise RuntimeError('outputs disabled')
        if len(values) != 2:
            raise ValueError('two pulses required')
        for i,value in enumerate(values):
            if not allowed(i, value):
                raise ValueError('pulse out of range')
            if abs(value - self.values[i]) > 18:
                raise ValueError('pulse step too large')
        for i,value in enumerate(values):
            if abs(value - self.values[i]) >= 2:
                if self.channels[i].duty_val(value * 1000) < 0:
                    raise RuntimeError('PWM write failed')
                self.values[i] = value

    def close(self):
        while self.channels:
            try:
                err.check_raise(self.channels.pop().disable(), 'PWM disable')
            except Exception as exc:
                print('PWM disable:', exc, flush=True)
