from hoomd import *
import hoomd
import gsd.hoomd
from hoomd import md
import numpy as np
from datetime import datetime
import argparse
import os

# Simulation parameters
dt = 1e-4 # time step
t_rand = 10 # randomization time
t_eq = 10 # equilibration time
t_samp = 1000 # sampling time
N_image = 300 # number of image snapshots

# Get system parameters from the command line
parser = argparse.ArgumentParser()
parser.add_argument('N', type=float) # number of particles
parser.add_argument('phi', type=float) # colloid volume fraction
parser.add_argument('salt_conc', type=float) # salt conc
parser.add_argument('hamaker', type=float) # VdW strength
parser.add_argument('z', type=float) # 
parser.add_argument('rmin', type=float) # VdW rmin
parser.add_argument('debye_length', type=float)

# Store command line parameters
args = parser.parse_args()
N = args.N
phi = args.phi
salt_conc = args.salt_conc #concentration in mM
hamaker = args.hamaker # kTs
z = args.z # Volts
r_min = args.rmin
k = args.debye_length # meters

#Compute debye length and renormalized charge
radius = 1e-8 # This is the reference radius
charge = 4 * np.pi * 80 * 8.85418782E-12 * radius * z * (1 + radius/k)
gamma_es = charge**2 / ((4 * np.pi * 80 * 8.85418782E-12 * radius * 293.15 * 1.38064852E-23) * (1 + radius/k)**2)

# Prefix for output files
fileprefix = 'phi0.01/N{}_phi{}_salt(mM){}_A{}_z{}_rmin{}'.format(N, phi, salt_conc, hamaker, z, r_min)

#New folder for each sim
os.makedirs(fileprefix, exist_ok=True)

fileprefix = 'phi0.01/N{}_phi{}_salt(mM){}_A{}_z{}_rmin{}/sim'.format(N, phi, salt_conc, hamaker, z, r_min)

# Compute numbers of time steps
N_rand = int(np.round(t_rand/dt))
N_eq = int(np.round(t_eq/dt))
N_samp = int(np.round(t_samp/dt))
N_imageperiod = int(np.round(N_samp/N_image)) 

#Check if previous gsd file exists
if os.path.exists(fileprefix+'.gsd'):
    # Initialize the execution context
    hoomd.context.initialize()

    # Read the GSD file
    current_frame = gsd.hoomd.open(name=fileprefix+'.gsd',mode='r')
    system = hoomd.init.read_gsd(filename=fileprefix+'.gsd',frame=len(current_frame)-1)

    #Calculate remaining number of frames
    N_remaining = N_samp - (len(current_frame)-1)*N_imageperiod

    # Create neighbor list
    nl = md.nlist.cell()

    # Hard sphere potential
    def hs_potential(r, rmin, rmax, dt):
        U = 1./(4.*dt)*(2. - r)**2.
        F = 1./(2.*dt)*(2. - r)
        return(U, F)

    # VdW potential assuming monodisperse again
    def vdw_potential(r, rmin, rmax, A):
        U = -(A/3)*(1/(r**2 - 4) + 1/(r**2) + 0.5*np.log((r**2 - 4)/(r**2))) 
        F = -(A/3)*((2*r)/(r**2 - 4)**2 + 2/(r**3) - r/(r**2 - 4) + 1/r) 
        return(U, F)

    # Screening potential
    def screen_potential(r, rmin, rmax, k, gamma_es):
        U = gamma_es*np.exp(-(radius/k)*(r-2))/(r)
        F =  F = gamma_es * np.exp(-(radius/k)*(r-2)) * (radius/(k*r) + 1/r**2)
        return(U, F)

    # Interpolation table for hard sphere repulsions
    hs = hoomd.md.pair.table(width=1000, nlist=nl)
    hs.pair_coeff.set('A', 'A', func=hs_potential, rmin=0., rmax=2.0, coeff=dict(dt=dt))

    # Interpolation table for VdW attraction
    vdw = hoomd.md.pair.table(width=1000, nlist=nl)
    vdw.pair_coeff.set('A', 'A', func=vdw_potential, rmin=r_min, rmax=6.0, coeff=dict(A=hamaker))

    # Interpolation table for Screened repulsion
    screen = hoomd.md.pair.table(width=1000, nlist=nl)
    screen.pair_coeff.set('A', 'A', func=screen_potential, rmin=r_min, rmax=6.0, coeff=dict(deb_length=debye_length, gamma_es=gamma_es))

    # Establish BD integrator.
    all = hoomd.group.all()
    md.integrate.mode_standard(dt=dt)
    bd = md.integrate.brownian(group=all, kT=1, seed=datetime.now().microsecond)
    bd.set_gamma('A', gamma=1.)

    #Skip to the next frame (for not duplicating)
    hoomd.run(N_imageperiod)

    # Set up sampling
    hoomd.dump.gsd(filename=fileprefix+'.gsd', period=N_imageperiod, group=all, overwrite=False)

    #Run the simulation
    hoomd.run(N_remaining-N_imageperiod+1)
# else fileprefix+'.gsd' doesn't exist do this 
else:
    # Initialize particles on a simple cubic lattice
    N_unit = int(np.round(N**(1./3.))) # number of unit cells in each dimension
    L_unit = (4.*np.pi/(3.*phi))**(1./3.) # unit cell dimension

    # Initialize the execution context
    hoomd.context.initialize()
    system = hoomd.init.create_lattice(unitcell=hoomd.lattice.sc(a=L_unit, type_name='A'), n=N_unit)

    # Set particle diameter
    for p in system.particles: p.diameter = 2.

    # Create neighbor list
    nl = md.nlist.cell()

    # Hard sphere potential
    def hs_potential(r, rmin, rmax, dt):
        U = 1./(4.*dt)*(2. - r)**2.
        F = 1./(2.*dt)*(2. - r)
        return(U, F)

    # VdW potential assuming monodisperse again
    def vdw_potential(r, rmin, rmax, A):
        U = -(A/3)*(1/(r**2 - 4) + 1/(r**2) + 0.5*np.log((r**2 - 4)/(r**2))) 
        F = -(A/3)*((2*r)/(r**2 - 4)**2 + 2/(r**3) - r/(r**2 - 4) + 1/r) 
        return(U, F)

    # Screening potential
    def screen_potential(r, rmin, rmax, k, gamma_es):
        U = gamma_es*np.exp(-(radius/k)*(r-2))/(r)
        F = gamma_es*np.exp(-(radius/k)*(r-2))*((radius/k)/r + 1/(r**2))
        return(U, F)

    # Interpolation table for hard sphere repulsions
    hs = hoomd.md.pair.table(width=1000, nlist=nl)
    hs.pair_coeff.set('A', 'A', func=hs_potential, rmin=0., rmax=2.0, coeff=dict(dt=dt))

    # Interpolation table for VdW attraction
    vdw = hoomd.md.pair.table(width=1000, nlist=nl)
    vdw.pair_coeff.set('A', 'A', func=vdw_potential, rmin=r_min, rmax=8.0, coeff=dict(A=hamaker))

    # Interpolation table for Screened repulsion
    screen = hoomd.md.pair.table(width=1000, nlist=nl)
    screen.pair_coeff.set('A', 'A', func=screen_potential, rmin=r_min, rmax=6.0, coeff=dict(k=k, gamma_es=gamma_es))

    # Establish BD integrator.
    all = hoomd.group.all()
    md.integrate.mode_standard(dt=dt)
    bd = md.integrate.brownian(group=all, kT=1, seed=datetime.now().microsecond)
    bd.set_gamma('A', gamma=1.)

    # Randomize as hard spheres
    vdw.disable()
    screen.disable()
    hoomd.run(N_rand)

    # Turn on Electric and VdW interactions
    vdw.enable()
    screen.enable()
    hoomd.run(N_eq)

    # Set up sampling
    hoomd.dump.gsd(filename=fileprefix+'.gsd', period=N_imageperiod, group=all, overwrite=True)

    # Run samping period
    hoomd.run(N_samp+1)
