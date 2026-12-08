"""
basic geometric kernel

`collection_efficiency` scales the geometric sweep-out rate and hence acts as
the collision efficiency: the `coalescence_efficiency` of the `Collision` and
`Coalescence` dynamics is applied on top of it, so the effective collection
efficiency is the product of the two (with the default `ConstEc(Ec=1)`,
the kernel value alone determines the coalescence rate)
"""

from PySDM.dynamics.collisions.collision_kernels.impl.gravitational import Gravitational
from PySDM.physics import constants as const


class Geometric(Gravitational):
    def __init__(self, collection_efficiency=1.0, x="volume"):
        super().__init__()
        self.collection_efficiency = collection_efficiency
        self.x = x

    def __call__(self, output, is_first_in_pair):
        output.sum(self.particulator.attributes["radius"], is_first_in_pair)
        output **= 2
        output *= const.PI * self.collection_efficiency
        self.pair_tmp.distance(
            self.particulator.attributes["relative fall velocity"], is_first_in_pair
        )
        output *= self.pair_tmp
