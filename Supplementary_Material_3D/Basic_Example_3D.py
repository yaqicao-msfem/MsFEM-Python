"""
Basic 3D example for the open-source multiscale finite-element framework.

This file is the recommended starting point for new users.
In most cases, users only need to modify the material properties, mesh resolution,
voxel distribution, and the available boundary-condition options defined in ``Basic_Example_3D``.
The main numerical procedures are implemented in ``Main_3D.py``.

Workflow
--------
1. Define the base-material properties.
2. Define the coarse mesh and the fine voxel resolution inside each coarse element.
3. Define ``Input_voxel`` for all coarse elements and ``All_voxel``.
4. Use the default macro-scale boundary condition (``macro_BCtype = 1``),
   or implement a user-defined macro-scale loading and support condition in ``Macro_solve_3D_stiffness`` in ``Main_3D.py``.
5. Use the default micro-scale linear boundary condition (``micro_BCtype = 1``),
or implement an additional ``Generate_*BC_8nodes_stiffness`` routine and connect it to the corresponding branch in ``EMsFEM_main_3D_stiffness``.
6. Call ``Main_3D`` to run both EMsFEM and the full-scale FEM reference model.
7. Post-process the returned results as needed, for example by printing selected quantities or creating user-defined visualization figures.

Boundary-condition limitations
------------------------------
The current open-source version provides only one predefined macro-scale boundary-condition case: ``macro_BCtype = 1``.
The left surface of the model is fixed and a unit point load in the negative z-direction is applied at the built-in lower-right corner node.
Users who need different loads or supports should modify ``Macro_solve_3D_stiffness`` in ``Main_3D.py``
and define the corresponding constrained DOFs, free DOFs, prescribed displacements, and external forces.

The current open-source version also provides only ``micro_BCtype = 1``, corresponding to linear boundary conditions (LBC) on the fine-scale subproblem.
Users who need other micro-scale boundary conditions should implement the corresponding ``Generate_*BC_8nodes_stiffness``-type routine
and add the associated solution branch in ``EMsFEM_main_3D_stiffness``.

Mesh convention
---------------
The original variable naming is retained for compatibility.
In the current array layout:
- ``nelX`` and ``nelx`` count elements along the y-direction.
- ``nelY`` and ``nely`` count elements along the x-direction.
- ``nelZ`` and ``nelz`` count elements along the z-direction.
Therefore, one coarse-cell voxel field has shape ``(nelx, nely, nelz) = (y, x, z)``.
"""

import numpy as np
from Main_3D import Main_3D

def Basic_Example_3D():
    """Run the basic 3D demonstration case.

    Users can create a new case by copying this function and modifying the parameters below.
    The default example uses a homogeneous voxel field so that the organization of ``Input_voxel`` and ``All_voxel`` is explicit.

    Returns
    -------
    None
        This example function does not explicitly return variables.
        The numerical results returned by ``Main_3D`` are stored in the local variables below.
        Users can select quantities of interest for their own post-processing, including printing numerical values,
        exporting data, or creating customized displacement, stress, and strain visualizations.
    """

    E0 = 1.0
    emu0 = 0.3
    type = 3          # 3D solid problem.
    delta = 0.001
    DX, DY, DZ = 1.0, 1.0, 1.0
    nelX, nelY, nelZ = 2, 3, 2
    nelx, nely, nelz = 20, 20, 20
    Coarse_ele_num = nelX * nelY * nelZ

    # This homogeneous example uses 1.0 everywhere.
    # Users can replace this array with their own voxelized microstructure while preserving the same dimensions.
    Input_voxel = np.ones((nelx, nely, nelz, Coarse_ele_num), dtype=float)
    All_voxel = np.ones((nelx * nelX, nely * nelY, nelz * nelZ), dtype=float)

    # Macro-scale boundary condition.
    # Only macro_BCtype = 1 is predefined in the current open-source code.
    # The default model fixes the left surface and applies a unit point load in the negative z-direction at the built-in lower-right corner node.
    # For other loading or support conditions, modify Macro_solve_3D_stiffness in Main_3D.py.
    macro_BCtype = 1

    # Micro-scale boundary condition.
    # Only micro_BCtype = 1 is currently implemented: 1 = linear boundary conditions (LBC).
    # For another micro-scale boundary condition, implement the required Generate_*BC_8nodes_stiffness routine and add the corresponding branch in EMsFEM_main_3D_stiffness in Main_3D.py.
    micro_BCtype = 1

    (Dis_res_EMs, Dis_res_Downscale_EMs, CEKs_EMs, Compliance_EMs, Strain_Downscale_EMs, Stress_Downscale_EMs, Dis_res_FEA, Compliance_FEA) = \
        Main_3D(E0, emu0, type, delta, DX, DY, DZ, nelX, nelY, nelZ, nelx, nely, nelz, Input_voxel, All_voxel, macro_BCtype, micro_BCtype)

    # Users may post-process the results according to their own needs.
    # Examples:
    print(f"Compliance_EMs: {Compliance_EMs:.8f}")
    print(f"Compliance_FEA: {Compliance_FEA:.8f}")
    print(f"Max displacement (MsFEM): {np.max(Dis_res_EMs):.8f}")
    print(f"Max displacement (FEM): {np.max(Dis_res_FEA):.8f}")
    # Custom displacement, stress, or strain visualization can also be added here.


if __name__ == "__main__":
    Basic_Example_3D()
