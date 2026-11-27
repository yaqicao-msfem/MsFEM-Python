"""
Predefined 2D parent-cell level-set functions used by the voxel generator.

The integer ``microtype`` selects one of the built-in geometric patterns.
These functions are intended to provide convenient example geometries for the open-source framework.
Users can add new patterns by extending the ``if/elif`` block with another level-set expression and a new integer index.

This module only defines geometry fields;
the conversion from level-set values to element-wise material fractions is performed in ``generate_voxel_all.py``.
"""

import numpy as np

def LevelSetFuns_ParentCells_2D_stiffness(x, y, microtype):
    """Evaluate one or more predefined parent-cell level-set patterns.

    Returns
    -------
    phis : ndarray or list of ndarray
        Level-set field corresponding to the selected parent-cell topology.
        The returned array has the same shape as ``x`` and ``y``

    Notes
    -----
    The current voxel-generation workflow uses one ``microtype`` for all coarse elements.
    Spatial variation of the microstructure geometry can be introduced through the four geometry parameters provided for each coarse element in ``Input``.
    """
    
    # Recenter the supplied coordinate grid at the origin.
    x = x - (np.max(x) + np.min(x)) / 2
    y = y - (np.max(y) + np.min(y)) / 2
    mt = int(microtype)
    a, b = 2.0, 2.0
        
    # Select one of the predefined parent-cell topology functions.
    if mt == 0:
        # Predefined pattern 0.
        phi4 = -np.abs(b * x - a * y)
        phi4 = phi4 - (np.max(phi4) + np.min(phi4)) / 2
        phi4 = phi4 / np.max(phi4)
        phi5 = -np.abs(b * x + a * y)
        phi5 = phi5 - (np.max(phi5) + np.min(phi5)) / 2
        phi5 = phi5 / np.max(phi5)
        phi6 = np.maximum(phi4, phi5)
        phi6 = phi6.reshape(x.shape)
        phi6 = phi6 - (np.max(phi6) + np.min(phi6)) / 2
        phi6 = phi6 / np.max(phi6)
        phi = phi6
            
    elif mt == 1:
        # Predefined pattern 1.
        phi1 = np.abs(y)
        phi1 = phi1 - (np.max(phi1) + np.min(phi1)) / 2
        phi1 = phi1 / np.max(phi1)
        phi2 = np.abs(x)
        phi2 = phi2 - (np.max(phi2) + np.min(phi2)) / 2
        phi2 = phi2 / np.max(phi2)
        phi3 = np.maximum(phi1, phi2)
        phi3 = phi3.reshape(x.shape)
        phi3 = phi3 - (np.max(phi3) + np.min(phi3)) / 2
        phi3 = phi3 / np.max(phi3)
        phi = phi3
            
    elif mt == 2:
        # Predefined pattern 2.
        phi1 = np.abs(y)
        phi1 = phi1 - (np.max(phi1) + np.min(phi1)) / 2
        phi1 = phi1 / np.max(phi1)
        phi2 = np.abs(x)
        phi2 = phi2 - (np.max(phi2) + np.min(phi2)) / 2
        phi2 = phi2 / np.max(phi2)
        phi3 = np.maximum(phi1, phi2)
        phi4 = -np.abs(b * x - a * y)
        phi4 = phi4 - (np.max(phi4) + np.min(phi4)) / 2
        phi4 = phi4 / np.max(phi4)
        phi5 = -np.abs(b * x + a * y)
        phi5 = phi5 - (np.max(phi5) + np.min(phi5)) / 2
        phi5 = phi5 / np.max(phi5)
        phi6 = np.maximum(phi4, phi5)
        phi7 = np.maximum(phi3, phi6)
        phi7 = phi7.reshape(x.shape)
        phi7 = phi7 - (np.max(phi7) + np.min(phi7)) / 2
        phi7 = phi7 / np.max(phi7)
        phi = phi7

    elif mt == 3:
        # Predefined pattern 3.
        phi1 = np.abs(y)
        phi1 = phi1 - (np.max(phi1) + np.min(phi1)) / 2
        phi1 = phi1 / np.max(phi1)
        phi2 = np.abs(x)
        phi2 = phi2 - (np.max(phi2) + np.min(phi2)) / 2
        phi2 = phi2 / np.max(phi2)
        phi3 = np.maximum(phi1, phi2)
        phi4 = 1.0 - np.abs(x)
        phi5 = np.maximum(phi3, phi4)
        phi5 = phi5.reshape(x.shape)
        phi5 = phi5 - (np.max(phi5) + np.min(phi5)) / 2
        phi5 = phi5 / np.max(phi5)
        phi = phi5

    elif mt == 4:
        # Predefined pattern 4.
        phi1 = np.abs(y)
        phi1 = phi1 - (np.max(phi1) + np.min(phi1)) / 2
        phi1 = phi1 / np.max(phi1)
        phi2 = np.abs(x)
        phi2 = phi2 - (np.max(phi2) + np.min(phi2)) / 2
        phi2 = phi2 / np.max(phi2)
        phi3 = np.maximum(phi1, phi2)
        phi4 = 1.0 - np.abs(y)
        phi5 = np.maximum(phi3, phi4)
        phi5 = phi5.reshape(y.shape)
        phi5 = phi5 - (np.max(phi5) + np.min(phi5)) / 2
        phi5 = phi5 / np.max(phi5)
        phi = phi5

    elif mt == 5:
        # Predefined pattern 5.
        phi1 = np.abs(y)
        phi1 = phi1 - (np.max(phi1) + np.min(phi1)) / 2
        phi1 = phi1 / np.max(phi1)
        phi2 = np.abs(x)
        phi2 = phi2 - (np.max(phi2) + np.min(phi2)) / 2
        phi2 = phi2 / np.max(phi2)
        phi3 = np.maximum(phi1, phi2)
        phi4 = -np.abs(b * x + a * y)
        phi4 = phi4 - (np.max(phi4) + np.min(phi4)) / 2
        phi4 = phi4 / np.max(phi4)
        phi5 = np.maximum(phi3, phi4)
        phi5 = phi5.reshape(y.shape)
        phi5 = phi5 - (np.max(phi5) + np.min(phi5)) / 2
        phi5 = phi5 / np.max(phi5)
        phi = phi5

    elif mt == 6:
        # Predefined pattern 6.
        phi1 = np.abs(y)
        phi1 = phi1 - (np.max(phi1) + np.min(phi1)) / 2
        phi1 = phi1 / np.max(phi1)
        phi2 = np.abs(x)
        phi2 = phi2 - (np.max(phi2) + np.min(phi2)) / 2
        phi2 = phi2 / np.max(phi2)
        phi3 = np.maximum(phi1, phi2)
        phi4 = -np.abs(b * x - a * y)
        phi4 = phi4 - (np.max(phi4) + np.min(phi4)) / 2
        phi4 = phi4 / np.max(phi4)
        phi5 = np.maximum(phi3, phi4)
        phi5 = phi5.reshape(y.shape)
        phi5 = phi5 - (np.max(phi5) + np.min(phi5)) / 2
        phi5 = phi5 / np.max(phi5)
        phi = phi5

    elif mt == 7:
        # Predefined pattern 7.
        phi1 = np.abs(x) + np.abs(y)
        phi1 = phi1 - (np.max(phi1) + np.min(phi1)) / 2
        phi1 = phi1 / np.max(phi1)
        phi2 = -phi1
        phi3 = np.maximum(phi1, phi2)
        phi3 = phi3.reshape(x.shape)
        phi3 = phi3 - (np.max(phi3) + np.min(phi3)) / 2
        phi3 = phi3 / np.max(phi3) / 1.3
        phi = -phi3
            
    elif mt == 8:
        # Predefined pattern 8.
        radius = 0.5
        phi1 = x**2 + y**2 - radius**2
        phi1 = phi1.reshape(x.shape)
        phi1 = phi1 / np.max(np.abs(phi1))
        phi = phi1
                
    return phi