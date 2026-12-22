# FEniCSx-Multiple-Dirichlet-BC
Finite element solution of the 2D Poisson equation using FEniCSx with multiple Dirichlet and Neumann boundary conditions, exact solution comparison, and numerical error analysis.
# FEniCSx Multiple Dirichlet Boundary Conditions

## Overview

This project presents a finite element solution of the two-dimensional Poisson equation using FEniCSx with multiple Dirichlet and Neumann boundary conditions.

The numerical solution is compared with a known analytical solution, with additional visualization and pointwise error analysis along the horizontal centerline.

## Problem Definition

The Poisson equation is solved on a unit square domain.

The exact solution is:

$$
u(x,y)=1+x^2+2y^2
$$

The source term is:

$$
f=-6
$$

### Boundary Conditions

- Left boundary: u = 1 + 2y²
- Right boundary: u = 2 + 2y²
- Bottom boundary: zero Neumann flux
- Top boundary: prescribed Neumann flux

## Numerical Implementation

- Structured triangular mesh
- 10 × 10 mesh subdivisions
- First-order Lagrange finite elements
- Multiple Dirichlet boundary conditions
- Variational formulation using UFL
- PETSc direct solver (LU)
- L2 error calculation
- Maximum nodal error calculation
- Centerline solution comparison
- Pointwise absolute error analysis

## Simulation Results

### Numerical Solution

![Numerical solution](multiple_dirichlet.png)

### Numerical vs. Exact Solution

Comparison along the horizontal centerline at y = 0.5.

![Numerical and exact solution](comparison_uh_vs_exact.png)

### Pointwise Error

Absolute error at the sampled points along y = 0.5.

![Pointwise error](error_uh_vs_exact_y0.5.png)

The provided results show agreement near floating-point precision at the sampled mesh points. This does not imply zero error throughout the domain.

## Dependencies

- Python
- FEniCSx (DOLFINx)
- UFL
- PETSc
- mpi4py
- NumPy
- PyVista
- Matplotlib

## Running the Code

Run in a configured FEniCSx environment using a single process:

```bash
python fenicsx_multiple_dirichlet_bc.py
```

## Reference

Adapted from Jørgen S. Dokken's FEniCSx tutorial:

[Setting multiple Dirichlet condition](https://jsdokken.com/dolfinx-tutorial/stable/chapter3/multiple_dirichlet.html)

Original tutorial license:
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Additional work includes centerline comparison plots and pointwise error visualization.

## Adapted Implementation By

Mohammad Rezanejadnafouti

Department of Civil Engineering

Case Western Reserve University

Email: mxr861@case.edu
