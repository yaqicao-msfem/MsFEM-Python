"""
Core 3D solver functions for the open-source multiscale finite-element framework.

The public entry point is ``Main_3D``. It performs two analyses for the same voxelized three-dimensional structure:

1. EMsFEM:
   Each coarse hexahedral element is represented by an equivalent 24 x 24 stiffness matrix obtained from a fine-scale voxel subproblem.
   The global coarse problem is then solved and the coarse displacement field is downscaled to recover fine-scale displacement, strain, and stress.

2. Full-scale FEM:
   All voxels are assembled directly into a global fine hexahedral mesh and solved as a reference model.

Coordinate / mesh convention
---------------
- ``DX``, ``DY``, ``DZ``: coarse-element dimensions along x, y, and z.
- ``nelX``, ``nelY``, ``nelZ``: numbers of coarse elements along y, x, and z.
- ``nelx``, ``nely``, ``nelz``: numbers of fine voxel elements inside each coarse element along y, x, and z.

Material convention
-------------------
``Input_voxel`` stores an element-wise material multiplier.
Values close to 1 represent the base material and values close to 0 represent void/very soft material.
A small lower bound ``delta`` is used during stiffness assembly to avoid singular systems.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.sparse import coo_matrix
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse import issparse
from matplotlib.cm import ScalarMappable
from scipy.interpolate import RegularGridInterpolator

def Main_3D(E0, emu0, type, delta, DX, DY, DZ, nelX, nelY, nelZ, nelx, nely, nelz, Input_voxel, All_voxel, macro_BCtype, micro_BCtype):
    """Run the complete 3D EMsFEM and full-scale FEM analyses.

    Parameters
    ----------
    E0 : float
        Young's modulus of the solid base material.
    emu0 : float
        Poisson's ratio of the solid base material.
    type : int
        Constitutive-model selector. The current 3D framework is intended to use ``type = 3`` for a three-dimensional isotropic solid.
    delta : float
        Small positive material/stiffness floor used to regularize nearly void elements.
    DX, DY, DZ : float
        Physical dimensions of one coarse element along x, y, and z.
    nelX, nelY, nelZ : int
        Number of coarse elements along y, x, and z, respectively.
    nelx, nely, nelz : int
        Number of fine voxel elements inside each coarse element along y, x, and z, respectively.
    Input_voxel : ndarray, shape (nelx, nely, nelz, n_cells)
        Local voxel/material fields for all coarse elements.
        Slice ``e`` stores the fine material distribution of coarse element ``e``.
    All_voxel : ndarray
        Assembled global voxel/material field of the complete structure with shape ``(nelx * nelX, nely * nelY, nelz * nelZ)``.
    macro_BCtype : int
        Macro-scale loading/support selector.
        Only ``1`` is predefined in the current open-source version.
        To add another case, modify ``Macro_solve_3D_stiffness``.
    micro_BCtype : int
        Fine-scale subproblem boundary-condition selector.
        Only ``1`` is currently implemented, corresponding to linear boundary conditions.

    Returns
    -------
    Dis_res_EMs : ndarray
        Coarse-grid displacement-magnitude field obtained by EMsFEM.
    Dis_res_Downscale_EMs : ndarray
        Reconstructed fine-grid displacement DOF vector from EMsFEM.
    CEKs_EMs : ndarray, shape (24, 24, nelX * nelY * nelZ)
        Equivalent stiffness matrix of each coarse hexahedral element.
    Compliance_EMs : float
        Global compliance from the EMsFEM coarse solve.
    Strain_Downscale_EMs : ndarray
        Reconstructed fine-element strain components.
    Stress_Downscale_EMs : ndarray
        Reconstructed fine-element stress components.
    Dis_res_FEA : ndarray
        Displacement-magnitude field from the full-scale FEM reference model.
    Compliance_FEA : float
        Compliance from the full-scale FEM reference model.

    Notes
    -----
    The function displays a 3D voxel visualization before solving.
    Users can perform additional post-processing in ``Basic_Example_3D.py`` using the returned quantities.
    """
    
    nelxx, nelyy, nelzz = nelx * nelX, nely * nelY, nelz * nelZ
    LX, LY, LZ = DX * nelY, DY * nelX, DZ * nelZ
    
    ## Choose computational methods
    # EMsFEM
    (Dis_res_EMs, Dis_res_Downscale_EMs, CEKs_EMs, Compliance_EMs, Strain_Downscale_EMs, Stress_Downscale_EMs) = \
        EMsFEM_main_3D_stiffness(Input_voxel, nelX, nelY, nelZ, DX, DY, DZ, E0, emu0, type, macro_BCtype, micro_BCtype, delta)
    # Full_scale FEM
    (Dis_res_FEA, Compliance_FEA) = FEA_main_3D_stiffness(All_voxel, LX, LY, LZ, E0, emu0, type, delta, macro_BCtype)

    return Dis_res_EMs, Dis_res_Downscale_EMs, CEKs_EMs, Compliance_EMs, Strain_Downscale_EMs, Stress_Downscale_EMs, Dis_res_FEA, Compliance_FEA 
    

def EMsFEM_main_3D_stiffness(Input_voxel, nelX, nelY, nelZ, DX, DY, DZ, E0, emu0, type, macro_BCtype, micro_BCtype, delta):
    """Construct and solve the 3D EMsFEM coarse model.

    For each coarse hexahedral element, a fine voxel model is assembled and 24 subproblem basis solutions are computed.
    The basis columns correspond to the three displacement components of the eight coarse-element corner nodes.
    These basis vectors are used to form one equivalent 24 x 24 stiffness matrix per coarse element.
    
    Notes
    -----
    To add another micro-scale boundary condition, implement the required ``Generate_*BC_8nodes_stiffness`` routine,
    together with any corresponding application/solution routine if needed,
    and add a new ``micro_BCtype`` branch in this function.
    """
    
    Coarse_ele_num = nelX * nelY * nelZ
    LX, LY, LZ = DX * nelY, DY * nelX, DZ * nelZ
    nelx, nely, nelz, _ = Input_voxel.shape
    dx, dy, dz = DX / nely, DY / nelx, DZ / nelz
    SN = [None] * Coarse_ele_num
    CEKs = np.zeros((24, 24, Coarse_ele_num), dtype=float)

    if micro_BCtype == 1:
        for e in range(Coarse_ele_num):
            voxel_sub = np.maximum(Input_voxel[:, :, :, e], delta)
            nelx_i, nely_i, nelz_i = voxel_sub.shape
            dx_i, dy_i, dz_i = DX / nely_i, DY / nelx_i, DZ / nelz_i

            # Preprocessing
            iK, jK, sK, ndof = FEA_pre_3D_stiffness(dx_i, dy_i, dz_i, voxel_sub, E0, emu0, type, delta)
            K = coo_matrix((sK.flatten(order='F'), (iK.flatten(order='F'), jK.flatten(order='F'))), shape=(ndof, ndof)).tocsr()
            K = (K + K.T) / 2
            F = np.zeros((ndof, 24), dtype=float)

            # Subproblem solution: 8-node / 24-DOF linear boundary conditions.
            U0, BC_dof, free_dof = Generate_LBC_8nodes_stiffness_analytical(nelx_i, nely_i, nelz_i)
            # U0, BC_dof, free_dof = Generate_LBC_8nodes_stiffness_numerical(nelx_i, nely_i, nelz_i)
            U_sub = Apply_LBC_stiffness(K, U0, F, BC_dof, free_dof)
            SN[e] = U_sub
            CEKs[:, :, e] = U_sub.T @ (K @ U_sub)
            
    # Macro_solve and Downscale
    Dis_res_EMs, _, U, _, Compliance_EMs = Macro_solve_3D_stiffness(LX, LY, LZ, nelX, nelY, nelZ, CEKs, macro_BCtype)
    Dis_res_Downscale_EMs, Strain_Downscale_EMs, Stress_Downscale_EMs = Downscale_3D_stiffness(dx, dy, dz, nelX, nelY, nelZ, nelx, nely, nelz, U, SN, E0, emu0, type, Input_voxel)

    return (Dis_res_EMs, Dis_res_Downscale_EMs, CEKs, Compliance_EMs, Strain_Downscale_EMs, Stress_Downscale_EMs)


def FEA_main_3D_stiffness(All_voxel, LX, LY, LZ, E0, emu0, type, delta, macro_BCtype):
    """Run the full-scale 3D fine-mesh FEM reference analysis.
    """
    
    All_voxel = np.maximum(All_voxel, delta)
    nelx, nely, nelz = All_voxel.shape
    dx, dy, dz = LX / nely, LY / nelx, LZ / nelz
    nodes_1 = np.array([
        [0, 0, 0], [dx, 0, 0], [dx, dy, 0], [0, dy, 0],
        [0, 0, dz], [dx, 0, dz], [dx, dy, dz], [0, dy, dz]])
    nel = nelx * nely * nelz

    ## Element stiffness matrix template
    dim = 3
    sizeOfC = 3 * (dim - 1)
    nIndDcomp = 9
    map = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2], [3, 3], [4, 4], [5, 5]]
    D0 = Get_D_from_Youngs(E0, emu0, type)
    DD0 = np.array([D0[map[i][0], map[i][1]] for i in range(nIndDcomp)])
    All_voxel_flat = All_voxel.flatten(order='C')
    D_kron = np.kron(All_voxel_flat, DD0)
    D = D_kron.reshape(nIndDcomp, 1, nel, order = 'F')
    B, J = Stiffness_Matrix_FineEle_pre(nodes_1)
    Ke_template = np.zeros((24, 24, nIndDcomp))
    for i in range(nIndDcomp):
        C = np.zeros((sizeOfC, sizeOfC), dtype = np.float64)
        row, col = map[i]
        C[row, col] = 1.0
        C[col, row] = 1.0
        Ke_template[:, :, i] = Stiffness_Matrix_compute(B, J, C)

    sK = Stiffness_Matrix_FineEle(Ke_template, D)
    Dis_res_FEA, _, _, _, Compliance_FEA = Macro_solve_3D_stiffness(LX, LY, LZ, nelx, nely, nelz, sK, macro_BCtype)
    
    return Dis_res_FEA, Compliance_FEA


def FEA_pre_3D_stiffness(dx, dy, dz, Voxel, E0, emu0, type, delta):
    """Prepare fine-scale 3D stiffness data for sparse assembly.

    The routine constructs the element-to-DOF map for 8-node hexahedral elements,
    evaluates the isotropic constitutive coefficients, builds the element stiffness templates,
    and returns the arrays needed to assemble the global sparse stiffness matrix.

    Returns
    -------
    iK, jK : ndarray
        Row and column index arrays for sparse stiffness assembly.
    sK : ndarray
        Element stiffness values arranged for sparse assembly.
    ndof : int
        Total number of displacement degrees of freedom.
    """
    
    Voxel = np.maximum(np.asarray(Voxel, dtype=float), delta)
    nelx, nely, nelz = Voxel.shape
    nx, ny, nz = nelx + 1, nely + 1, nelz + 1
    nel = nelx * nely * nelz
    ndof = 3 * nx * ny * nz

    # Element-to-DOF mapping; keep the ordering consistent with Macro_solve_3D_stiffness.
    nodenrs = np.arange(1, nx * ny * nz + 1).reshape(nx, ny, nz, order='F')
    edofVec = nodenrs[:-1, :-1, :-1].flatten()
    offset = np.array([
        0, 1, 2,
        3 * nx + 0, 3 * nx + 1, 3 * nx + 2,
        3 * nx + 3, 3 * nx + 4, 3 * nx + 5,
        3, 4, 5,
        3 * nx * ny + 0, 3 * nx * ny + 1, 3 * nx * ny + 2,
        3 * nx * ny + 3 * nx + 0, 3 * nx * ny + 3 * nx + 1, 3 * nx * ny + 3 * nx + 2,
        3 * nx * ny + 3 * nx + 3, 3 * nx * ny + 3 * nx + 4, 3 * nx * ny + 3 * nx + 5,
        3 * nx * ny + 3, 3 * nx * ny + 4, 3 * nx * ny + 5], dtype=int)
    edofMat = np.tile(3 * edofVec - 2, (24, 1)).T + np.tile(offset, (nel, 1))
    edofMat -= 1

    # Elastic constitutive matrix
    dim = 3
    sizeOfC = 3 * (dim - 1)  # 6
    nIndDcomp = 9
    map_D = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2], [3, 3], [4, 4], [5, 5]]
    D0 = Get_D_from_Youngs(E0, emu0, type)
    DD0 = np.array([D0[r, c] for r, c in map_D], dtype=float)
    material = Voxel.flatten(order='C')
    D = np.kron(material, DD0).reshape(nIndDcomp, 1, nel, order='F')

    # Element stiffness matrix template
    nodes_1 = np.array([
        [0, 0, 0], [dx, 0, 0], [dx, dy, 0], [0, dy, 0],
        [0, 0, dz], [dx, 0, dz], [dx, dy, dz], [0, dy, dz]], dtype=float)
    B, J = Stiffness_Matrix_FineEle_pre(nodes_1)
    Ke_template = np.zeros((24, 24, nIndDcomp), dtype=float)
    for i, (row, col) in enumerate(map_D):
        C = np.zeros((sizeOfC, sizeOfC), dtype=float)
        C[row, col] = 1.0
        C[col, row] = 1.0
        Ke_template[:, :, i] = Stiffness_Matrix_compute(B, J, C)

    # Sparse stiffness-matrix representation
    iK = np.kron(edofMat, np.ones((24, 1))).T
    jK = np.kron(edofMat, np.ones((1, 24))).T
    sK = Stiffness_Matrix_FineEle(Ke_template, D)

    return iK.astype(int), jK.astype(int), sK, ndof


def Generate_LBC_8nodes_stiffness_analytical(nelx, nely, nelz):
    """Generate analytical linear boundary conditions for 24 basis cases.

    Trilinear hexahedral shape functions interpolate the displacement of the fine-scale boundary from the eight coarse-element corner nodes.
    Each corner has three displacement components, resulting in 8 x 3 = 24 basis columns.

    Returns
    -------
    U0 : ndarray, shape (ndof, 24)
        Prescribed/interpolated displacement values for the 24 basis cases.
        The columns are ordered as corner 1 (ux, uy, uz), corner 2 (ux, uy, uz), ..., corner 8 (ux, uy, uz).
    BC_dof : ndarray
        Boundary DOF indices used to impose the interpolated displacement values for each basis case.
    free_dof : list of ndarray
        DOF arrays used by the linear solver for the 24 basis cases.

    Corner ordering
    ---------------
    1: (-x, -y, -z)
    2: (+x, -y, -z)
    3: (+x, +y, -z)
    4: (-x, +y, -z)
    5: (-x, -y, +z)
    6: (+x, -y, +z)
    7: (+x, +y, +z)
    8: (-x, +y, +z)
    """
    
    nx, ny, nz = nelx + 1, nely + 1, nelz + 1
    ndof = 3 * nx * ny * nz
    nodenrs = np.arange(nx * ny * nz).reshape(nx, ny, nz, order='F')

    # Boundary nodes of a hexahedral sub-cell
    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
    boundary_mask = (ii == 0) | (ii == nelx) | (jj == 0) | (jj == nely) | (kk == 0) | (kk == nelz)
    boundary_nodes = nodenrs[boundary_mask].astype(int)
    boundary_dofs = np.column_stack([
        3 * boundary_nodes,
        3 * boundary_nodes + 1,
        3 * boundary_nodes + 2,]).ravel()

    # Normalized coordinates: x follows nely, y follows nelx, z follows nelz
    x = 2.0 * jj[boundary_mask] / max(nely, 1) - 1.0
    y = 2.0 * ii[boundary_mask] / max(nelx, 1) - 1.0
    z = 2.0 * kk[boundary_mask] / max(nelz, 1) - 1.0

    N = np.vstack([
        (1 - x) * (1 - y) * (1 - z),
        (1 + x) * (1 - y) * (1 - z),
        (1 + x) * (1 + y) * (1 - z),
        (1 - x) * (1 + y) * (1 - z),
        (1 - x) * (1 - y) * (1 + z),
        (1 + x) * (1 - y) * (1 + z),
        (1 + x) * (1 + y) * (1 + z),
        (1 - x) * (1 + y) * (1 + z)]) / 8.0

    U0 = np.zeros((ndof, 24), dtype=float)
    for a in range(8):
        for comp in range(3):
            U0[3 * boundary_nodes + comp, 3 * a + comp] = N[a]

    BC_dof = np.tile(boundary_dofs, (24, 1))
    all_dofs = np.arange(ndof)
    free_dof = [all_dofs for _ in range(24)]

    return U0, BC_dof, free_dof


def Generate_LBC_8nodes_stiffness_numerical(nelx, nely, nelz):
    """Generate the alternative numerical form of 3D linear boundary conditions.

    For each corner basis mode, nonzero trilinear boundary displacements are imposed only on the three faces adjacent to that corner.
    Other boundary DOFs are treated as zero-displacement DOFs,
    while the interior and active DOFs are solved from the local finite-element equations.

    Returns
    -------
    U0 : ndarray, shape (ndof, 24)
        Boundary displacement values for the 24 corner-component basis cases.
    BC_dof : ndarray
        Active prescribed DOF indices for each basis case.
    free_dof : list of ndarray
        DOF indices retained in the solve for each basis case.
    """

    nx, ny, nz = nelx + 1, nely + 1, nelz + 1
    ndof = 3 * nx * ny * nz
    nodenrs = np.arange(nx * ny * nz).reshape(nx, ny, nz, order='F')

    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
    boundary_mask = (
        (ii == 0) | (ii == nelx) |
        (jj == 0) | (jj == nely) |
        (kk == 0) | (kk == nelz))
    boundary_nodes = nodenrs[boundary_mask].astype(int)
    all_BC_dof = np.column_stack([3 * boundary_nodes, 3 * boundary_nodes + 1, 3 * boundary_nodes + 2]).ravel()
    all_dof = np.arange(ndof)

    # Normalized coordinates.
    x = 2.0 * jj / max(nely, 1) - 1.0
    y = 2.0 * ii / max(nelx, 1) - 1.0
    z = 2.0 * kk / max(nelz, 1) - 1.0
    
    corner_signs = [
        (-1.0, -1.0, -1.0),
        ( 1.0, -1.0, -1.0),
        ( 1.0,  1.0, -1.0),
        (-1.0,  1.0, -1.0),
        (-1.0, -1.0,  1.0),
        ( 1.0, -1.0,  1.0),
        ( 1.0,  1.0,  1.0),
        (-1.0,  1.0,  1.0)]
    num_face_nodes = (nx * ny + nx * nz + ny * nz - nx - ny - nz + 1)

    U0 = np.zeros((ndof, 24), dtype=float)
    BC_dof = np.zeros((24, num_face_nodes), dtype=int)
    free_dof = []

    for a, (sx, sy, sz) in enumerate(corner_signs):
        x_face = (jj == 0) if sx < 0 else (jj == nely)
        y_face = (ii == 0) if sy < 0 else (ii == nelx)
        z_face = (kk == 0) if sz < 0 else (kk == nelz)
        active_face_mask = boundary_mask & (x_face | y_face | z_face)
        active_nodes = nodenrs[active_face_mask].astype(int)
        N_a = ((1.0 + sx * x) * (1.0 + sy * y) * (1.0 + sz * z)) / 8.0
        active_values = N_a[active_face_mask]

        sort_id = np.argsort(active_nodes)
        active_nodes = active_nodes[sort_id]
        active_values = active_values[sort_id]

        for comp in range(3):
            case_id = 3 * a + comp
            active_dof = 3 * active_nodes + comp
            BC_dof[case_id, :] = active_dof
            U0[active_dof, case_id] = active_values
            fixed_dof = np.setdiff1d(all_BC_dof, active_dof)
            free_dof.append(np.setdiff1d(all_dof, fixed_dof))

    return U0, BC_dof, free_dof


def Apply_LBC_stiffness(K, U0, F, BC_dof, free_dof):
    """Solve the 24 fine-scale basis problems under linear BCs.

    Prescribed boundary displacements are imposed using a penalty stiffness.
    The resulting displacement fields form the fine-scale basis matrix used to construct the equivalent coarse-element stiffness.
    """
    
    if issparse(K):
        max_k = np.max(np.abs(K.data)) if K.nnz > 0 else 1.0
    else:
        max_k = np.max(np.abs(K)) if K.size > 0 else 1.0
        
    alpha = 1e6 * max(max_k, 1.0)
    num_case = BC_dof.shape[0]
    U = U0.copy()
    for i in range(num_case):
        dofs_i = np.asarray(BC_dof[i], dtype=int)
        U_temp = U0[:, i].copy()
        F_temp = F[:, i].copy()
        F_temp[dofs_i] += alpha * U_temp[dofs_i]

        if issparse(K):
            penalty = coo_matrix((np.full(dofs_i.shape, alpha, dtype=float), (dofs_i, dofs_i)), shape=K.shape).tocsr()
            K_temp = (K + penalty).tocsr()
            fd_i = np.asarray(free_dof[i], dtype=int)
            U_temp[fd_i] = spsolve(K_temp[fd_i, :][:, fd_i], F_temp[fd_i])
        else:
            K_temp = K.copy()
            K_temp[dofs_i, dofs_i] += alpha
            fd_i = np.asarray(free_dof[i], dtype=int)
            U_temp[fd_i] = np.linalg.solve(K_temp[np.ix_(fd_i, fd_i)], F_temp[fd_i])
        U[:, i] = U_temp

    return U


def Macro_solve_3D_stiffness(LX, LY, LZ, nelX, nelY, nelZ, CEKs, macro_BCtype):
    """Assemble and solve the global 3D equilibrium problem.

    Parameters
    ----------
    nelX, nelY, nelZ : int
        Number of hexahedral elements along y, x, and z in the mesh being assembled.
        For EMsFEM these are coarse-element counts;
        for the full-scale FEM call they are the complete fine-mesh counts.
    CEKs : ndarray
        Element stiffness matrices, typically with shape ``(24, 24, nelX * nelY * nelZ)``.
    macro_BCtype : int
        Macro-scale boundary/load selector. Only ``macro_BCtype = 1`` is predefined in the current open-source implementation.

    Returns
    -------
    Dis_res_EMs : ndarray
        Nodal displacement-magnitude field.
    K : scipy.sparse.csr_matrix
        Assembled global stiffness matrix.
    U : ndarray
        Solved global displacement DOF vector.
    F : ndarray
        Global force vector.
    Compliance_EMs : float
        Global compliance, evaluated as ``U.T @ K @ U``.

    Notes
    -----
    For ``macro_BCtype = 1``, the left surface is fixed and a unit point load in the negative z-direction
    is applied at the built-in lower-right corner node ``(x = max, y = min, z = min)``.

    To implement another macro-scale case, users should modify this function
    and define the constrained DOFs, free DOFs, prescribed displacements,
    and force vector consistently before solving the reduced equilibrium system.
    """
    
    ndof = 3 * (nelX + 1) * (nelY + 1) * (nelZ + 1)
    U = np.zeros(ndof)
    F = np.zeros(ndof)
    
    ## Element-to-DOF mapping
    nodenrs = np.arange(1, (1 + nelX) * (1 + nelY) * (1 + nelZ) + 1).reshape(1 + nelX, 1 + nelY, 1 + nelZ, order = 'F') # Node numbering consistent with the solver array convention.
    edofVec = nodenrs[:-1, :-1, :-1].flatten() # Reference corner-node number for each hexahedral element.
    offset = np.array([
        0, 1, 2,
        3 * (nelX + 1) + 0, 3 * (nelX + 1) + 1, 3 * (nelX + 1) + 2,
        3 * (nelX + 1) + 3, 3 * (nelX + 1) + 4, 3 * (nelX + 1) + 5,
        3, 4, 5,
        3 * (nelX + 1) * (nelY + 1) + 0, 3 * (nelX + 1) * (nelY + 1) + 1, 3 * (nelX + 1) * (nelY + 1) + 2,
        3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 0, 3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 1, 3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 2,
        3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 3, 3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 4, 3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 5,
        3 * (nelX + 1) * (nelY + 1) + 3, 3 * (nelX + 1) * (nelY + 1) + 4, 3 * (nelX + 1) * (nelY + 1) + 5])
    edofMat = np.tile(3 * edofVec - 2, (24, 1)).T + np.tile(offset, (nelX * nelY * nelZ, 1))
    edofMat -= 1
    
    ## Boundary-condition DOF setting
    left_nodes = nodenrs[:, 0, :].astype(int).ravel(order='F') - 1
    Dis_dof = np.column_stack([3 * left_nodes, 3 * left_nodes + 1, 3 * left_nodes + 2]).ravel()
    free_dof = np.setdiff1d(np.arange(ndof), Dis_dof)
    
    if macro_BCtype == 1:
        node = int(nodenrs[0, -1, 0]) - 1
        F[3 * node + 2] += -1.0
    else:
        # No additional macro boundary-condition cases are defined in the
        # current open-source version. To support another case, define U, F,
        # constrained DOFs, and free DOFs in this branch before the solve.
        pass
    
    ## Global stiffness-matrix assembly
    iK = np.kron(edofMat, np.ones((24, 1))).T
    jK = np.kron(edofMat, np.ones((1, 24))).T
    iK_flat = iK.flatten(order = 'F')
    jK_flat = jK.flatten(order = 'F')
    sK = CEKs.flatten(order = 'F')
    K = csr_matrix((sK, (iK_flat, jK_flat)), shape = (ndof, ndof))
    K = (K + K.T) / 2
    
    ## Global displacement solution and compliance
    U[Dis_dof] = 0.0
    K_free = K[free_dof, :][:, free_dof]
    U[free_dof] = spsolve(K_free, F[free_dof])
    Compliance_EMs = U.dot(K.dot(U))
    Ux = U[0::3].reshape(nelX + 1, nelY + 1, nelZ + 1, order = 'F')
    Uy = U[1::3].reshape(nelX + 1, nelY + 1, nelZ + 1, order = 'F')
    Uz = U[2::3].reshape(nelX + 1, nelY + 1, nelZ + 1, order = 'F')
    U_all = np.sqrt(Ux ** 2 + Uy ** 2 + Uz ** 2)
    Dis_res_EMs = U_all.copy()
    Smoothing(LX, LY, LZ, nelX, nelY, nelZ, Dis_res_EMs)
    
    return Dis_res_EMs, K, U, F, Compliance_EMs


def Downscale_3D_stiffness(dx, dy, dz, nelX, nelY, nelZ, nelx, nely, nelz, Dis_res_EMs, SN, E0, emu0, type, Input_voxel):
    """Recover fine-scale displacement, strain, and stress from EMsFEM.

    The global coarse displacement DOFs are mapped to each coarse element and multiplied by its fine-scale basis matrix ``SN``.
    The reconstructed fine displacement field is then used to evaluate element-center strains and stresses.
    """
    
    nelxx, nelyy, nelzz = nelx * nelX, nely * nelY, nelz * nelZ
    nx_f, ny_f, nz_f = nelxx + 1, nelyy + 1, nelzz + 1
    ndof_fine = 3 * nx_f * ny_f * nz_f
    Dis_res_Downscale_EMs = np.zeros(ndof_fine, dtype=float)

    # Coarse-element DOF map; keep the ordering consistent with Macro_solve_3D_stiffness.
    nodenrs_c = np.arange(1, (nelX + 1) * (nelY + 1) * (nelZ + 1) + 1).reshape(nelX + 1, nelY + 1, nelZ + 1, order='F')
    edofVec_c = nodenrs_c[:-1, :-1, :-1].flatten()
    offset_c = np.array([
        0, 1, 2,
        3 * (nelX + 1) + 0, 3 * (nelX + 1) + 1, 3 * (nelX + 1) + 2,
        3 * (nelX + 1) + 3, 3 * (nelX + 1) + 4, 3 * (nelX + 1) + 5,
        3, 4, 5,
        3 * (nelX + 1) * (nelY + 1) + 0, 3 * (nelX + 1) * (nelY + 1) + 1, 3 * (nelX + 1) * (nelY + 1) + 2,
        3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 0,
        3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 1,
        3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 2,
        3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 3,
        3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 4,
        3 * (nelX + 1) * (nelY + 1) + 3 * (nelX + 1) + 5,
        3 * (nelX + 1) * (nelY + 1) + 3,
        3 * (nelX + 1) * (nelY + 1) + 4,
        3 * (nelX + 1) * (nelY + 1) + 5], dtype=int)
    edofMat_c = np.tile(3 * edofVec_c - 2, (24, 1)).T + np.tile(offset_c, (nelX * nelY * nelZ, 1))
    edofMat_c -= 1

    nodenrs_f = np.arange(nx_f * ny_f * nz_f).reshape(nx_f, ny_f, nz_f, order='F')
    for iy in range(nelX):
        for ix in range(nelY):
            for iz in range(nelZ):
                coarseindex = (iy * nelY + ix) * nelZ + iz
                ele_tem = Dis_res_EMs[edofMat_c[coarseindex]]
                ele_fine = SN[coarseindex] @ ele_tem

                local_global_nodes = nodenrs_f[
                    iy * nelx:(iy + 1) * nelx + 1,
                    ix * nely:(ix + 1) * nely + 1,
                    iz * nelz:(iz + 1) * nelz + 1].ravel(order='F')
                global_dofs = np.column_stack([
                    3 * local_global_nodes,
                    3 * local_global_nodes + 1,
                    3 * local_global_nodes + 2]).ravel()
                Dis_res_Downscale_EMs[global_dofs] = ele_fine

    # Fine-element DOF map for strain/stress recovery
    nell = nelxx * nelyy * nelzz
    nodenrs_e = np.arange(1, nx_f * ny_f * nz_f + 1).reshape(nx_f, ny_f, nz_f, order='F')
    edofVec = nodenrs_e[:-1, :-1, :-1].flatten()
    offset = np.array([
        0, 1, 2,
        3 * nx_f + 0, 3 * nx_f + 1, 3 * nx_f + 2,
        3 * nx_f + 3, 3 * nx_f + 4, 3 * nx_f + 5,
        3, 4, 5,
        3 * nx_f * ny_f + 0, 3 * nx_f * ny_f + 1, 3 * nx_f * ny_f + 2,
        3 * nx_f * ny_f + 3 * nx_f + 0, 3 * nx_f * ny_f + 3 * nx_f + 1, 3 * nx_f * ny_f + 3 * nx_f + 2,
        3 * nx_f * ny_f + 3 * nx_f + 3, 3 * nx_f * ny_f + 3 * nx_f + 4, 3 * nx_f * ny_f + 3 * nx_f + 5,
        3 * nx_f * ny_f + 3, 3 * nx_f * ny_f + 4, 3 * nx_f * ny_f + 5], dtype=int)
    eedofMat = np.tile(3 * edofVec - 2, (24, 1)).T + np.tile(offset, (nell, 1))
    eedofMat -= 1

    nodes_1 = np.array([
        [0, 0, 0], [dx, 0, 0], [dx, dy, 0], [0, dy, 0],
        [0, 0, dz], [dx, 0, dz], [dx, dy, dz], [0, dy, dz]], dtype=float)
    B = Stress_pre_3D(nodes_1)
    Strain_Downscale_EMs = B @ Dis_res_Downscale_EMs[eedofMat.T]

    # Rebuild the global voxel field from Input_voxel; ordering matches the fine-element map (C-order over y, x, z).
    Voxel_global = np.zeros((nelxx, nelyy, nelzz), dtype=float)
    for iy in range(nelX):
        for ix in range(nelY):
            for iz in range(nelZ):
                coarseindex = (iy * nelY + ix) * nelZ + iz
                Voxel_global[
                    iy * nelx:(iy + 1) * nelx,
                    ix * nely:(ix + 1) * nely,
                    iz * nelz:(iz + 1) * nelz] = Input_voxel[:, :, :, coarseindex]

    D0 = Get_D_from_Youngs(E0, emu0, type)
    material = np.maximum(Voxel_global.flatten(order='C'), 1e-12)
    D_storage = D0[:, :, None] * material[None, None, :]
    Stress_2D = np.einsum('ijk,jk->ik', D_storage, Strain_Downscale_EMs)
    Stress_Downscale_EMs = Stress_2D.reshape(6, 1, nell, order='F')
    
    return Dis_res_Downscale_EMs, Strain_Downscale_EMs, Stress_Downscale_EMs


def Get_D_from_Youngs(E0, emu0, type):
    """Construct the isotropic elastic constitutive matrix.

    Parameters
    ----------
    type : int
        Constitutive-model selector.
        ``type = 3`` returns the 6 x 6 three-dimensional isotropic elastic matrix used by ``Main_3D``.
        The original helper also retains 2D branches for ``type = 1`` and ``type = 2``.
    """
    
    if type == 3:
        D0_3D = E0 / ((1 + emu0) * (1 - 2 * emu0))
        D = np.array([
            [1 - emu0,        emu0,      emu0,                   0,                   0,                   0],
            [    emu0,    1 - emu0,      emu0,                   0,                   0,                   0],
            [    emu0,        emu0,  1 - emu0,                   0,                   0,                   0],
            [       0,           0,         0,  (1 - 2 * emu0) / 2,                   0,                   0],
            [       0,           0,         0,                   0,  (1 - 2 * emu0) / 2,                   0],
            [       0,           0,         0,                   0,                   0,  (1 - 2 * emu0) / 2]])
        D = D0_3D * D
        
    else:
        D = np.zeros((3, 3))
        D0_2D = E0 / (1 - emu0 ** 2) if type == 1 else E0 * (1 - emu0)/((1 + emu0) * (1 - 2 * emu0))
        D = np.array([
            [1.0, emu0,                0], 
            [emu0, 1.0,                0],
            [   0,   0, (1 - emu0) / 2.0]])
        D = D0_2D * D
    return D


def Stiffness_Matrix_FineEle_pre(nodes_1):
    """Precompute Q8 hexahedral B-matrices and Jacobians.

    An eight-point 2 x 2 x 2 Gauss integration rule is used for the 8-node hexahedral finite element.

    Parameters
    ----------
    nodes_1 : ndarray, shape (8, 3)
        Physical coordinates of the eight element nodes.

    Returns
    -------
    B : list of ndarray
        Six-by-24 strain-displacement matrices at the eight Gauss points.
    J : list of ndarray
        Corresponding 3 x 3 Jacobian matrices.
    """
    
    point = 1.0 / np.sqrt(3)
    gauss_point = np.array([
        [-1, -1, -1],
        [ 1, -1, -1],
        [ 1,  1, -1],
        [-1,  1, -1],
        [-1, -1,  1],
        [ 1, -1,  1],
        [ 1,  1,  1],
        [-1,  1,  1]]) * point
    B = []
    J = []
    
    for i in range(8):
        p = gauss_point[i, 0]
        s = gauss_point[i, 1]
        t = gauss_point[i, 2]
        
        shape_deriv = np.array([
            # dN/dp
            [ -(1-s)*(1-t)/8,  (1-s)*(1-t)/8,  (1+s)*(1-t)/8, -(1+s)*(1-t)/8,
              -(1-s)*(1+t)/8,  (1-s)*(1+t)/8,  (1+s)*(1+t)/8, -(1+s)*(1+t)/8 ],
            # dN/ds
            [ -(1-p)*(1-t)/8, -(1+p)*(1-t)/8,  (1+p)*(1-t)/8,  (1-p)*(1-t)/8,
              -(1-p)*(1+t)/8, -(1+p)*(1+t)/8,  (1+p)*(1+t)/8,  (1-p)*(1+t)/8 ],
            # dN/dt
            [ -(1-p)*(1-s)/8, -(1+p)*(1-s)/8, -(1+p)*(1+s)/8, -(1-p)*(1+s)/8,
              (1-p)*(1-s)/8,  (1+p)*(1-s)/8,  (1+p)*(1+s)/8,  (1-p)*(1+s)/8 ]])
        J_i = shape_deriv @ nodes_1
        pnxyz = np.linalg.solve(J_i, shape_deriv)
        
        B_i = np.zeros((6, 24))
        for j in range(8):
            col = 3 * j
            dx, dy, dz = pnxyz[:, j]
            B_i[0, col]   = dx
            B_i[1, col + 1] = dy
            B_i[2, col + 2] = dz
            B_i[3, col]   = dy
            B_i[3, col + 1] = dx
            B_i[4, col + 1] = dz
            B_i[4, col + 2] = dy
            B_i[5, col]   = dz
            B_i[5, col + 2] = dx
        
        B.append(B_i)
        J.append(J_i)
    
    return B, J


def Stiffness_Matrix_compute(B, J, D):
    """Integrate a 24 x 24 hexahedral element stiffness matrix.

    Parameters
    ----------
    D : ndarray
        Constitutive/coefficient matrix used in the stiffness integral.

    Returns
    -------
    Kes : ndarray
        Element stiffness matrix. A single 24 x 24 matrix is returned for one coefficient matrix;
        a stacked result is retained when multiple coefficient matrices are supplied.
    """
    
    D = np.asarray(D, dtype=float)
    Kes = np.zeros((24, 24), dtype=float)
    for Bi, Ji in zip(B, J):
        BiT = Bi.T
        det_J = np.linalg.det(Ji)
        BK = BiT @ D
        BKB = BK @ Bi
        Kes += BKB * det_J
    
    return Kes
    
    
def Stiffness_Matrix_FineEle(Ke_template, Ds):
    """Combine stiffness templates with element constitutive coefficients.

    Parameters
    ----------
    Ke_template : ndarray, shape (24, 24, n_components)
        Element stiffness contribution associated with each independent constitutive-matrix component.
    Ds : ndarray, shape (n_components, 1, n_elements)
        Constitutive coefficients for every fine element.

    Returns
    -------
    K_elem : ndarray, shape (24, 24, n_elements)
        Stiffness matrix of every fine hexahedral element.
    """
    
    nel = Ds.shape[2]
    comp_count = Ds.shape[0]
    K_elem = np.zeros((24, 24, nel))
    for comp in range(comp_count):
        ke = np.expand_dims(Ke_template[:, :, comp], axis = 2)
        ds_val = np.expand_dims(Ds[comp, 0, :], axis = (0, 1))
        K_elem += ke * ds_val
    
    return K_elem


def Stress_pre_3D(Nodes):
    """Compute the Q8 strain-displacement matrix at the element center.

    Returns
    -------
    B : ndarray, shape (6, 24)
        Strain-displacement matrix evaluated at natural coordinates
        ``(p, s, t) = (0, 0, 0)``.
    """
    
    p = s = t = 0.0
    shape_deriv = np.array([
        [-(1-s)*(1-t)/8,  (1-s)*(1-t)/8,  (1+s)*(1-t)/8, -(1+s)*(1-t)/8,
         -(1-s)*(1+t)/8,  (1-s)*(1+t)/8,  (1+s)*(1+t)/8, -(1+s)*(1+t)/8],
        [-(1-p)*(1-t)/8, -(1+p)*(1-t)/8,  (1+p)*(1-t)/8,  (1-p)*(1-t)/8,
         -(1-p)*(1+t)/8, -(1+p)*(1+t)/8,  (1+p)*(1+t)/8,  (1-p)*(1+t)/8],
        [-(1-p)*(1-s)/8, -(1+p)*(1-s)/8, -(1+p)*(1+s)/8, -(1-p)*(1+s)/8,
          (1-p)*(1-s)/8,  (1+p)*(1-s)/8,  (1+p)*(1+s)/8,  (1-p)*(1+s)/8]], dtype=float)
    J = shape_deriv @ Nodes
    pnxyz = np.linalg.solve(J, shape_deriv)

    B = np.zeros((6, 24), dtype=float)
    for a in range(8):
        col = 3 * a
        dx, dy, dz = pnxyz[:, a]
        B[0, col] = dx
        B[1, col + 1] = dy
        B[2, col + 2] = dz
        B[3, col] = dy
        B[3, col + 1] = dx
        B[4, col + 1] = dz
        B[4, col + 2] = dy
        B[5, col] = dz
        B[5, col + 2] = dx
    return B


def Smoothing(LX, LY, LZ, nelX, nelY, nelZ, Dis_res_EMs):
    x_nodes = np.linspace(0.0, LX, nelY + 1)
    y_nodes = np.linspace(0.0, LY, nelX + 1)
    z_nodes = np.linspace(0.0, LZ, nelZ + 1)

    x_centers = 0.5 * (x_nodes[:-1] + x_nodes[1:])
    y_centers = 0.5 * (y_nodes[:-1] + y_nodes[1:])
    z_centers = 0.5 * (z_nodes[:-1] + z_nodes[1:])
    interp = RegularGridInterpolator((y_nodes, x_nodes, z_nodes), Dis_res_EMs,
                                    method='linear', bounds_error=False, fill_value=None)

    Yc, Xc, Zc = np.meshgrid(y_centers, x_centers, z_centers, indexing='ij')
    voxel_disp = interp((Yc, Xc, Zc))
    
    x_edges = np.linspace(0.0, LX, nelY + 1)
    y_edges = np.linspace(0.0, LY, nelX + 1)
    z_edges = np.linspace(0.0, LZ, nelZ + 1)
    Y, X, Z = np.meshgrid(y_edges, x_edges, z_edges, indexing='ij')
    
    X_plot = X.transpose(1, 0, 2)
    Y_plot = Y.transpose(1, 0, 2)
    Z_plot = Z.transpose(1, 0, 2)
    voxel_plot = voxel_disp.transpose(1, 0, 2)
    
    norm = Normalize(vmin=Dis_res_EMs.min(), vmax=Dis_res_EMs.max())
    colors = plt.cm.jet(norm(voxel_plot))
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.voxels(X_plot, Y_plot, Z_plot, np.ones((nelY, nelX, nelZ), dtype=bool),
              facecolors=colors, edgecolors='k',linewidth=0.2)
    sm = ScalarMappable(norm=norm, cmap='jet')
    sm.set_array([])
    plt.colorbar(sm, ax=ax, pad=0.15, shrink=0.7, label='Displacement Magnitude')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_xticks(x_nodes, labels=[f'{v:g}' for v in x_nodes])
    ax.set_yticks(y_nodes, labels=[f'{v:g}' for v in y_nodes])
    ax.set_zticks(z_nodes, labels=[f'{v:g}' for v in z_nodes])
    ax.set_box_aspect((LX, LY, LZ), zoom = 0.9)
    plt.show()
    
    
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
})