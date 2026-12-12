from saxsfft import StructureFactor
import torch
import sys
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

'''
CHANGE FILE PATH
CHANGE LOOPING VARS AS NEEDED
HERE WE ARE PLOTTING ACROSS A RANGE OF HAMAKER CONSTANTS AND DEBYE LENGTHS,
AND THEN PLOTTING THEM ON A SUBPLOT GRID
'''
salts = [35.0]
hamakers = [50, 100]
zetas = [0.02]
debyes = [1e-9, 5e-9]

plt.figure(dpi=200)
fig, axes = plt.subplots(3, 4, sharex=True, sharey=True, figsize=(12, 9))
for h, salt in enumerate(salts):
    for i, hamaker in enumerate(hamakers):
        for j, zeta in enumerate(zetas):
            for k, debye in enumerate(debyes):
                # Use CUDA GPU
                sf = StructureFactor(
                    gsd_path='/path_to_your_gsds/sample_naming_scheme:/N8000_salt(mM){}_hamaker{}_zeta{}_debye{}'.format(salt, hamaker, zeta, debye),
                    N_grid=1000,
                    frames="last:100",
                    particle_diameter=10.0,
                    device='cuda'
                )
                # Compute 1D structure factor
                q, s = sf.compute_s_1d()

                # Plot the structure factor
                axes[k, i].loglog(q[4:-5]/100, s[4:-5])

                # Set logarithmic scale on both axes
                axes[k, i].set_xlabel('q($\AA^{-1}$)')
                axes[k, i].set_ylabel('S(q)')
                axes[k, i].set_title('k={} A={}'.format(debye, hamaker))

plt.savefig('/path_to_your_image_directory.png')
