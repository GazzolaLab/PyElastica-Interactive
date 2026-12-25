"""Reads glTF models, such as the terrains, as SVT meshes."""

import base64
import json
from pathlib import Path

import numpy as np
from svt import Mesh

_COMPONENT_TYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _read_buffer(uri, directory):
    if uri.startswith("data:"):
        return base64.b64decode(uri.split(",", 1)[1])
    return (directory / uri).read_bytes()


def _read_accessor(model, buffers, index):
    accessor = model["accessors"][index]
    view = model["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(_COMPONENT_TYPES[accessor["componentType"]]).newbyteorder("<")
    columns = _COMPONENTS[accessor["type"]]
    return np.ndarray(
        (accessor["count"], columns),
        dtype,
        buffer=buffers[view["buffer"]],
        offset=view.get("byteOffset", 0) + accessor.get("byteOffset", 0),
        strides=(view.get("byteStride", columns * dtype.itemsize), dtype.itemsize),
    )


def _node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * np.array(node.get("scale", [1, 1, 1]))
    matrix[:3, 3] = node.get("translation", [0, 0, 0])
    return matrix


def load_gltf(
    path, name, scale=1.0, orientation=np.eye(3), position=(0, 0, 0), texture=None
):
    """Return the parts of a glTF model as a list of `svt.Mesh`.

    Only the shape and the base color textures are read. SVT has no normal maps.

    Parameters
    ----------
    path : str or Path
        The .gltf file. Its buffers and textures are found relative to it.
    name : str
        Name of the model, followed by a number for each of its parts.
    scale : float
    orientation : array_like
        3x3 matrix applied after scaling. It may include a reflection.
    position : array_like
        Where the origin of the model is placed.
    texture : str or Path, optional
        Image used for every part, instead of the textures named in the file.
    """
    path = Path(path)
    model = json.loads(path.read_text(encoding="utf-8"))
    buffers = [_read_buffer(item["uri"], path.parent) for item in model["buffers"]]
    placement = np.eye(4)
    placement[:3, :3] = np.asarray(orientation) * scale
    placement[:3, 3] = position

    meshes = []

    def base_color_texture(primitive):
        if texture is not None:
            return Path(texture)
        material = model["materials"][primitive["material"]]
        image = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        source = model["textures"][image]["source"]
        return path.parent / model["images"][source]["uri"]

    def add_node(index, parent):
        node = model["nodes"][index]
        matrix = parent @ _node_matrix(node)
        if "mesh" in node:
            for primitive in model["meshes"][node["mesh"]]["primitives"]:
                attributes = primitive["attributes"]
                points = _read_accessor(model, buffers, attributes["POSITION"])
                normals = _read_accessor(model, buffers, attributes["NORMAL"])
                uv = _read_accessor(model, buffers, attributes["TEXCOORD_0"])
                faces = _read_accessor(model, buffers, primitive["indices"])
                faces = faces.reshape(-1, 3).astype(int)
                linear = matrix[:3, :3]
                if np.linalg.det(linear) < 0:  # a reflection turns faces inside out
                    faces = faces[:, ::-1]
                normals = normals @ np.linalg.inv(linear)
                normals /= np.linalg.norm(normals, axis=1, keepdims=True)

                mesh = Mesh(
                    f"{name}_{len(meshes)}",
                    vertices=(points @ linear.T + matrix[:3, 3]).T,
                    faces_indices=faces.T,
                )
                mesh.vertex_normals = normals.T
                # glTF measures v from the top of the image, SVT from the bottom
                mesh.uv_vectors = np.stack([uv[:, 0], 1 - uv[:, 1]])
                mesh.image_map.path = str(base_color_texture(primitive))
                meshes.append(mesh)
        for child in node.get("children", []):
            add_node(child, matrix)

    for root in model["scenes"][model.get("scene", 0)]["nodes"]:
        add_node(root, placement)
    return meshes
