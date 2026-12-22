# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #
#
# 2D Poisson equation with multiple Dirichlet boundary conditions.
# Mixed Dirichlet-Neumann conditions, exact solution comparison,
# L2 and nodal error analysis, and centerline visualization.
#
# Adapted from Jorgen S. Dokken, The FEniCSx tutorial:
# https://jsdokken.com/dolfinx-tutorial/stable/chapter3/multiple_dirichlet.html
# Original tutorial license: CC BY 4.0
# https://creativecommons.org/licenses/by/4.0/
# Changes include customized script setup and added centerline
# comparison and pointwise error plots.
#
from dolfinx import default_scalar_type
from dolfinx.fem import (
    Constant,
    Function,
    functionspace,
    assemble_scalar,
    dirichletbc,
    form,
    locate_dofs_geometrical,
)
from dolfinx.fem.petsc import LinearProblem
from dolfinx.mesh import create_unit_square
from dolfinx.plot import vtk_mesh

from mpi4py import MPI
from ufl import SpatialCoordinate, TestFunction, TrialFunction, dot, dx, ds, grad

import numpy as np
import pyvista


def u_exact(x):
    return 1 + x[0] ** 2 + 2 * x[1] ** 2


mesh = create_unit_square(MPI.COMM_WORLD, 10, 10)
V = functionspace(mesh, ("Lagrange", 1))
u = TrialFunction(V)
w = TestFunction(V)
x = SpatialCoordinate(mesh)
g = -4 * x[1]
f = Constant(mesh, default_scalar_type(-6))
a = dot(grad(w), grad(u)) * dx
L = w * f * dx - w * g * ds

dofs_L = locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0))
u_L = Function(V)
u_L.interpolate(lambda x: 1 + 2 * x[1] ** 2)
bc_L = dirichletbc(u_L, dofs_L)

dofs_R = locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 1))
u_R = Function(V)
u_R.interpolate(lambda x: 2 + 2 * x[1] ** 2)
bc_R = dirichletbc(u_R, dofs_R)

bcs = [bc_R, bc_L]

problem = LinearProblem(
    a,
    L,
    bcs=bcs,
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="multiple_dirichlet_",
)
uh = problem.solve()

V2 = functionspace(mesh, ("Lagrange", 2))
uex = Function(V2)
uex.interpolate(u_exact)
error_L2 = assemble_scalar(form((uh - uex) ** 2 * dx))
error_L2 = np.sqrt(MPI.COMM_WORLD.allreduce(error_L2, op=MPI.SUM))

u_vertex_values = uh.x.array
uex_1 = Function(V)
uex_1.interpolate(uex)
u_ex_vertex_values = uex_1.x.array
error_max = np.max(np.abs(u_vertex_values - u_ex_vertex_values))
error_max = MPI.COMM_WORLD.allreduce(error_max, op=MPI.MAX)
print(f"Error_L2 : {error_L2:.2e}")
print(f"Error_max : {error_max:.2e}")


pyvista.OFF_SCREEN=True
pyvista_cells, cell_types, geometry = vtk_mesh(V)
grid = pyvista.UnstructuredGrid(pyvista_cells, cell_types, geometry)
grid.point_data["u"] = uh.x.array
grid.set_active_scalars("u")

plotter = pyvista.Plotter()
plotter.add_text("uh", position="upper_edge", font_size=14, color="black")
plotter.add_mesh(grid, show_edges=True)
plotter.view_xy()
if not pyvista.OFF_SCREEN:
    plotter.show()
else:
    figure = plotter.screenshot("multiple_dirichlet.png")
    
import matplotlib.pyplot as plt

# --- Extract a 1D slice at y = 0.5 ---
# Get all mesh points
points = mesh.geometry.x

# Select points close to y = 0.5
mask = np.isclose(points[:, 1], 0.5, atol=1e-3)
x_slice = points[mask][:, 0]

# Evaluate uh on these points
uh_slice = uh.x.array[mask]

# Evaluate exact solution on these points
u_exact_slice = 1 + x_slice**2 + 2*(0.5**2)

# Sort for plotting
idx = np.argsort(x_slice)
x_slice = x_slice[idx]
uh_slice = uh_slice[idx]
u_exact_slice = u_exact_slice[idx]

#--- Plot numerical vs exact ---
plt.figure(figsize=(8,5))
plt.plot(x_slice, uh_slice, "o-", label="Numerical solution (uh)")
plt.plot(x_slice, u_exact_slice, "r--", label="Exact solution")
plt.xlabel("x")
plt.ylabel("u(x, 0.5)")
plt.title("Comparison of numerical and exact solution on y=0.5")
plt.legend()
plt.grid(True)
plt.savefig("comparison_uh_vs_exact.png", dpi=300, bbox_inches="tight")
plt.show()
# --- Plot error |uh - u_exact| on y = 0.5 ---
error_slice = np.abs(uh_slice - u_exact_slice)

plt.figure(figsize=(8,5))
plt.plot(x_slice, error_slice, "k-o", label="|uh - u_exact|")
plt.xlabel("x")
plt.ylabel("Error on y=0.5")
plt.title("Pointwise error on y=0.5")
plt.legend()
plt.grid(True)
plt.savefig("error_uh_vs_exact_y0.5.png", dpi=300, bbox_inches="tight")
plt.show()
