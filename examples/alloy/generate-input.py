#!/usr/bin/env python3
"""Generate a random, well-mixed two-species configuration for the
alloy example (periodic box, simple cubic lattice).

Usage:
    python3 generate-input.py [L] [h] [fraction_A] [seed] > inputs/alloy.dump

  L          box side (default 12.0); the box is [0, L]^3, periodic
  h          lattice spacing (default 0.5)
  fraction_A fraction of particles of species A (default 0.5)
  seed       random seed (default 1)

Species A has type 1 and species B type 2 (CahnHilliardParameters::type_A/B).
"""

import random
import sys

L = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
fraction_A = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1

rng = random.Random(seed)
n = int(round(L / h))

out = sys.stdout
out.write("ITEM: TIMESTEP\n0\n")
out.write("ITEM: NUMBER OF ATOMS\n%d\n" % (n ** 3))
out.write("ITEM: BOX BOUNDS pp pp pp\n")
for _ in range(3):
    out.write("%.10f %.10f\n" % (0.0, L))
out.write("ITEM: ATOMS id type x y z stdvq molarfraction chemicalmultp "
          "thermalmultp chemicalmultpbcc thermalmultpbcc\n")

idx = 1
for i in range(n):
    for j in range(n):
        for k in range(n):
            ptype = 1 if rng.random() < fraction_A else 2
            x, y, z = ((i + 0.5) * h, (j + 0.5) * h, (k + 0.5) * h)
            # molarfraction must lie in [0, 1]; it is recomputed by the model
            # thermalmultp (beta) is overwritten by the driver
            out.write("%d %d %.10f %.10f %.10f 0.01 0.5 0.0 1.0 0 0\n"
                      % (idx, ptype, x, y, z))
            idx += 1
