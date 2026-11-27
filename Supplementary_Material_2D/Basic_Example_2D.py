"""
Basic 2D example for the open-source multiscale finite-element framework.

This file is the recommended starting point for new users. 
In most cases, users only need to modify the material properties, mesh resolution,
microstructure parameters, and micro-boundary-condition options defined in ``Basic_Example_2D``.
The numerical procedures themselves are implemented in ``Main_2D.py``.

Workflow
--------
1. Define the base-material properties.
2. Define the coarse mesh and the fine voxel resolution inside each coarse element.
3. Generate ``Input_voxel`` and ``All_voxel`` using the supplied helper functions, or replace it with a user-defined voxel field having the required array shape.
4. Select the micro-boundary-condition type.
5. Use the default macro-boundary-condition setting (``macro_BCtype = 1``), 
   or define a user-specific macro-scale loading and support condition in ``Macro_solve_2D_stiffness`` in ``Main_2D.py``.
6. Call ``Main_2D`` to run both EMsFEM and the full-scale FEM reference model.
7. Post-process the returned results as needed, for example by printing selected quantities or creating user-defined visualization figures.

Notes
-----
The variable names ``nelX``/``nelY`` and ``nelx``/``nely`` follow the convention used by the original implementation.
In the current array layout, ``nelX`` and ``nelx`` count elements along the y-direction,
whereas ``nelY`` and ``nely`` count elements along the x-direction.

The current open-source version provides only one predefined macro-scale boundary-condition case: ``macro_BCtype = 1``,
corresponding to a point load applied at the lower-right corner of the structure.
Users who need different loading or support conditions should define them directly in ``Macro_solve_2D_stiffness`` in ``Main_2D.py``.
"""

import numpy as np

from Main_2D import Main_2D
from generate_voxel_all import generate_voxel_all
def Basic_Example_2D():
    """Run the basic 2D demonstration case.

    Users can create a new case by copying this function and modifying the parameters below.
    No changes to the main numerical procedures are required for cases that use the currently supported material model and micro-boundary conditions.

    
    Returns
    -------
    None
        This example function does not explicitly return variables. The results obtained from ``Main_2D`` are stored in the variables listed below.
        Users may select the quantities of interest and perform their own post-processing,
        such as printing numerical values, saving data, or creating customized visualization figures.
        
        The available results include:
        - ``Dis_res_EMs``:
          Coarse-scale displacement-amplitude field obtained by EMsFEM.
        - ``Dis_res_Downscale_EMs``:
          Fine-scale displacement field reconstructed from the EMsFEM solution.
        - ``CEKs_EMs``:
          Equivalent stiffness matrices of the coarse elements.
        - ``Compliance_EMs``:
          Compliance obtained from the EMsFEM analysis.
        - ``Strain_Downscale_EMs``:
          Fine-scale strain field reconstructed from EMsFEM.
        - ``Stress_Downscale_EMs``:
          Fine-scale stress field reconstructed from EMsFEM.
        - ``Dis_res_FEA``:
          Displacement-amplitude field obtained from the full-scale FEM model.
        - ``Compliance_FEA``:
          Compliance obtained from the full-scale FEM analysis.
    """
    
    E0 = 1.0
    emu0 = 0.3
    thick = 0.1
    type = 1                # plane stress
    delta = 0.001
    DX, DY = 1.0, 1.0
    nelX, nelY = 2, 4
    nelx, nely = 40, 40
    nelxx, nelyy = nelx * nelX, nely * nelY
    Coarse_ele_num = nelX * nelY
    
    Input = np.tile([0.2, 0.2, 0.2, 0.2], (Coarse_ele_num, 1))
    microtype = 0 # Select one predefined parent-cell topology (available types: 0-8).
    Input_voxel = generate_voxel_all(nelx, nely, microtype, Input)
    All_voxel = np.zeros((nelxx, nelyy))
    for i in range(1, Coarse_ele_num + 1):
        column_index = np.ceil(i / nelX).astype(int)
        row_index = i - (column_index - 1) * nelX
        row_start = (row_index - 1) * nelx
        row_end = row_start + nelx
        col_start = (column_index - 1) * nely
        col_end = col_start + nely
        All_voxel[row_start: row_end, col_start: col_end] = Input_voxel[:, :, i - 1]
 
    # Macro-scale boundary-condition type.
    # Currently, only macro_BCtype = 1 is predefined, corresponding to a point load applied at the lower-right corner of the structure.
    # For other loading or support conditions, modify Macro_solve_2D_stiffness in Main_2D.py.
    macro_BCtype = 1
    
    # Micro-scale boundary-condition type:
    # 1 = linear boundary conditions (LBC)
    # 2 = periodic boundary conditions (PBC)
    micro_BCtype = 1
    (Dis_res_EMs, Dis_res_Downscale_EMs, CEKs_EMs, Compliance_EMs, Strain_Downscale_EMs, Stress_Downscale_EMs, Dis_res_FEA, Compliance_FEA) = \
            Main_2D(E0, emu0, type, thick, delta, DX, DY, nelX, nelY, nelx, nely, Input_voxel, All_voxel, macro_BCtype, micro_BCtype)
    
    # Users may post-process the results according to their own needs.
    # Examples:
    print(f"Compliance_EMs: {Compliance_EMs:.8f}")
    print(f"Compliance_FEA: {Compliance_FEA:.8f}")
    print(f"Max displacement (MsFEM): {np.max(Dis_res_EMs):.8f}")
    print(f"Max displacement (FEM): {np.max(Dis_res_FEA):.8f}")
    # Custom displacement, stress, or strain visualization can also be added here.
   
    
if __name__ == "__main__":
    Basic_Example_2D()