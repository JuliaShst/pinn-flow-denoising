"""Writing vtk files for ParaView

Written by hand as xml so that pyvista is not needed just for the export,
every experiment writes clean.vtp, noisy.vtp and predicted.vtp so the three
can be compared next to each other
"""

import numpy as np


def save_vtp(path, points, fields):
    """Point cloud with fields as VTK PolyData (.vtp)

    Points is (N, 2) or (N, 3), the 2D case gets z = 0
    Fields is a dict name -> array (N,) or (N, k)
    """
    points = np.asarray(points, dtype=np.float32)
    if points.shape[1] == 2:
        points = np.hstack([points, np.zeros((points.shape[0], 1), dtype=np.float32)])
    N = points.shape[0]

    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">',
        '  <PolyData>',
        f'    <Piece NumberOfPoints="{N}" NumberOfVerts="{N}" '
        f'NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="0">',
    ]

    lines.append('      <PointData>')
    for name, arr in fields.items():
        arr = np.asarray(arr)
        data = arr.reshape(-1, 1) if arr.ndim == 1 else arr
        lines.append(
            f'        <DataArray type="Float32" Name="{name}" '
            f'NumberOfComponents="{data.shape[1]}" format="ascii">'
        )
        for row in data:
            lines.append('          ' + ' '.join(f'{v:.8e}' for v in row))
        lines.append('        </DataArray>')
    lines.append('      </PointData>')

    lines.append('      <Points>')
    lines.append(
        '        <DataArray type="Float32" NumberOfComponents="3" format="ascii">'
    )
    for row in points:
        lines.append('          ' + ' '.join(f'{v:.8e}' for v in row))
    lines.append('        </DataArray>')
    lines.append('      </Points>')

    lines.append('      <Verts>')
    lines.append(
        '        <DataArray type="Int32" Name="connectivity" format="ascii">'
    )
    lines.append('          ' + ' '.join(str(i) for i in range(N)))
    lines.append('        </DataArray>')
    lines.append(
        '        <DataArray type="Int32" Name="offsets" format="ascii">'
    )
    lines.append('          ' + ' '.join(str(i + 1) for i in range(N)))
    lines.append('        </DataArray>')
    lines.append('      </Verts>')

    lines.append('    </Piece>')
    lines.append('  </PolyData>')
    lines.append('</VTKFile>')

    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"  VTP saved: {path}  ({N} points)")


def save_pvd(path, timesteps, vtp_filenames):
    """Collection file so ParaView plays the vtp files as an animation"""
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="1.0" byte_order="LittleEndian">',
        '  <Collection>',
    ]
    for t_val, fname in zip(timesteps, vtp_filenames):
        lines.append(f'    <DataSet timestep="{t_val:.6e}" file="{fname}"/>')
    lines.append('  </Collection>')
    lines.append('</VTKFile>')

    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"  PVD saved: {path}  ({len(timesteps)} timesteps)")


def export_comparison_sets(out_dir, points_spatial, fields_by_set,
                           timesteps=None, time_values=None):
    """Writes the clean/noisy/predicted sets at once

    fields_by_set looks like {"clean": {...}, "noisy": {...}, "predicted": {...}}
    For the unsteady case pass time_values and timesteps, then it writes one
    vtp per time step and one pvd per set
    """
    import os
    os.makedirs(out_dir, exist_ok=True)

    for set_name, fields in fields_by_set.items():
        if timesteps is None:
            save_vtp(os.path.join(out_dir, f"{set_name}.vtp"), points_spatial, fields)
            continue

        vtp_names = []
        for ti, t_val in enumerate(timesteps):
            mask = np.abs(time_values - t_val) < 1e-6
            fname = f"{set_name}_{ti:04d}.vtp"
            vtp_names.append(fname)
            save_vtp(os.path.join(out_dir, fname), points_spatial[mask],
                     {k: v[mask] for k, v in fields.items()})
        save_pvd(os.path.join(out_dir, f"{set_name}.pvd"), timesteps, vtp_names)
