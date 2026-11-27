import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def diagnose(path, max_faces=12000000):
    with np.load(path, allow_pickle=False) as arrays:
        vertices, faces = arrays['vertices'], arrays['faces']
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError('Invalid mesh array shape')
    if not len(faces) or len(faces) > max_faces or faces.dtype.kind not in 'iu':
        raise ValueError('Empty mesh, invalid indices, or diagnostic face budget exceeded')
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError('Nonfinite mesh or out-of-range indices')
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(faces))
    counts = np.bincount(labels)
    details = []
    for component in np.argsort(-counts)[:8]:
        selected = faces[labels == component]
        indices, inverse = np.unique(selected, return_inverse=True)
        part = trimesh.Trimesh(vertices[indices], inverse.reshape((-1, 3)), process=False)
        edge_counts = np.bincount(part.edges_unique_inverse, minlength=len(part.edges_unique))
        boundary = part.edges_unique[edge_counts == 1]
        boundary_vertices = part.vertices[np.unique(boundary)] if len(boundary) else np.empty((0, 3))
        sample = boundary_vertices[np.linspace(0, len(boundary_vertices)-1, min(32, len(boundary_vertices)), dtype=int)] if len(boundary_vertices) else boundary_vertices
        details.append(dict(component=int(component), faces=int(counts[component]),
            face_fraction=float(counts[component]/len(faces)), bounds=part.bounds.tolist(),
            surface_area=float(part.area), boundary_edges=len(boundary),
            nonmanifold_edges=int((edge_counts > 2).sum()), boundary_samples=sample.tolist(),
            watertight=bool(part.is_watertight), winding_consistent=bool(part.is_winding_consistent)))
    return dict(finite_mesh=True, vertices=len(vertices), faces=len(faces), components=len(counts),
        watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent),
        is_volume=bool(mesh.is_volume), zero_area_faces=int((mesh.area_faces == 0).sum()),
        component_details=details, component_details_limit=8,
        unexamined_component_count=max(0, len(counts)-8),
        units='unchanged source mesh units', containment_or_solidity_proven=False,
        caveat='Bounds/face counts do not establish duplicate shells or justify component deletion. '
               'This diagnosis authorizes no edit; compare preserved surfaces after bounded cleanup.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mesh', type=Path)
    parser.add_argument('output', type=Path)
    arguments = parser.parse_args()
    with arguments.output.open('x') as stream:
        json.dump(diagnose(arguments.mesh), stream, indent=2, allow_nan=False)
