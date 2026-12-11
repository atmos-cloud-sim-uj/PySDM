"""
common code for products representing event rates
"""

import numpy as np

from PySDM.products.impl.product import Product


class RateProduct(Product):
    def __init__(self, name, unit, counter, dynamic):
        super().__init__(name=name, unit=unit)
        self.timestep_count = 0
        self.counter = counter
        self.dynamic = dynamic
        self.counter_value = None
        self._fetched = False

    def register(self, particulator):
        super().register(particulator)
        self.counter = getattr(self.particulator.dynamics[self.dynamic], self.counter)
        self.dynamic = None
        self.particulator.observers.append(self)
        self.counter_value = np.zeros_like(self.buffer)

    def notify(self):
        if self.counter_value is None:
            self.counter_value = np.zeros_like(self.buffer)
        if self._fetched:
            self.counter_value[:] = 0
            self.timestep_count = 0
            self._fetched = False
        self._download_to_buffer(self.counter)
        self.counter_value[:] += self.buffer[:]
        self.counter.fill(0)
        self.timestep_count += 1

    def _impl(self, **kwargs):
        if self.counter_value is None:
            return np.zeros_like(self.buffer)
        result = self.counter_value.copy()
        if self.timestep_count != 0:
            result[:] /= (
                self.timestep_count * self.particulator.dt * self.particulator.mesh.dv
            )
            self._download_to_buffer(self.particulator.environment["rhod"])
            result[:] /= self.buffer
            self._fetched = True
        return result
