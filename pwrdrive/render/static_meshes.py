"""A ``mujoco.Renderer`` that draws the CAD meshes from static vertex buffers.

MuJoCo compiles every mesh into an OpenGL display list. macOS plays a list back on the CPU,
vertex by vertex, on every frame; a vertex buffer stays on the GPU. Here MuJoCo draws all
but the plain meshes, whose lists are emptied in this context, and a second pass draws those
with the matrices, lights and framebuffer ``mjr_render`` leaves bound.
"""

from __future__ import annotations

import sys
from collections.abc import Collection

import llvmlite.binding as llvm
import mujoco
import numpy as np
from numba import types
from OpenGL import GL

from pwrdrive.jit_cache import nb

_STRIDE = 24  # float32 position, then normal
_NORMAL_AT = 12
_MIN_NORMAL_DOT = 0.8
_DRAWN_GROUPS = 3  # MjvOption's default shows geom groups 0, 1 and 2

if sys.platform == "darwin":
    llvm.load_library_permanently("/System/Library/Frameworks/OpenGL.framework/OpenGL")


def _gl(name, *args):
    return types.ExternalFunction(name, types.void(*args))


_u32, _i32, _ptr = types.uint32, types.int32, types.uintp
_enable = _gl("glEnable", _u32)
_disable = _gl("glDisable", _u32)
_enable_array = _gl("glEnableClientState", _u32)
_disable_array = _gl("glDisableClientState", _u32)
_blend_func = _gl("glBlendFunc", _u32, _u32)
_depth_mask = _gl("glDepthMask", types.uint8)
_alpha_func = _gl("glAlphaFunc", _u32, types.float32)
_bind = _gl("glBindBuffer", _u32, _u32)
_vertex_pointer = _gl("glVertexPointer", _i32, _u32, _i32, _ptr)
_normal_pointer = _gl("glNormalPointer", _u32, _i32, _ptr)
_push_matrix = _gl("glPushMatrix")
_pop_matrix = _gl("glPopMatrix")
_mult_matrix = _gl("glMultMatrixf", _ptr)
_color = _gl("glColor4fv", _ptr)
_material_v = _gl("glMaterialfv", _u32, _u32, _ptr)
_material = _gl("glMaterialf", _u32, _u32, types.float32)
_draw_elements = _gl("glDrawElements", _u32, _i32, _u32, _ptr)

_ARRAY, _ELEMENTS = int(GL.GL_ARRAY_BUFFER), int(GL.GL_ELEMENT_ARRAY_BUFFER)
_VERTICES, _NORMALS = int(GL.GL_VERTEX_ARRAY), int(GL.GL_NORMAL_ARRAY)
_FLOAT, _UINT, _TRIANGLES = int(GL.GL_FLOAT), int(GL.GL_UNSIGNED_INT), int(GL.GL_TRIANGLES)
_FACES, _SPECULAR = int(GL.GL_FRONT_AND_BACK), int(GL.GL_SPECULAR)
_SHININESS, _LIGHT0, _BLEND = int(GL.GL_SHININESS), int(GL.GL_LIGHT0), int(GL.GL_BLEND)
_ALPHA_TEST, _GREATER = int(GL.GL_ALPHA_TEST), int(GL.GL_GREATER)
_ALPHA, _REST = int(GL.GL_SRC_ALPHA), int(GL.GL_ONE_MINUS_SRC_ALPHA)


@nb.njit(nogil=True, cache=True)
def _draw(order, first_clear, buffers, looks, pos, mat, lights):
    """Draws the meshes in ``order``; those from ``first_clear`` on are blended."""
    pose, specular = np.zeros(16, np.float32), np.ones(4, np.float32)
    pose[15] = 1
    bound = 0
    for i in range(lights):
        _enable(_LIGHT0 + i)
    _enable_array(_VERTICES)
    _enable_array(_NORMALS)
    # Never rejects anything. Without it Apple's GPU shades small neighbouring triangles
    # together or apart from one frame to the next, and pictures of one state differ.
    _enable(_ALPHA_TEST)
    _alpha_func(_GREATER, 0)
    for n, k in enumerate(order):
        if n == first_clear:
            _enable(_BLEND)
            _blend_func(_ALPHA, _REST)
            _depth_mask(0)
        for c in range(3):
            for r in range(3):
                pose[4 * c + r] = mat[k, 3 * r + c]
            pose[12 + c] = pos[k, c]
        _push_matrix()
        _mult_matrix(pose.ctypes.data)
        _color(looks[k].ctypes.data)
        specular[:3] = looks[k, 4]
        _material_v(_FACES, _SPECULAR, specular.ctypes.data)
        _material(_FACES, _SHININESS, looks[k, 5])
        if buffers[k, 0] != bound:
            bound = buffers[k, 0]
            _bind(_ARRAY, bound)
            _bind(_ELEMENTS, buffers[k, 1])
            _vertex_pointer(3, _FLOAT, _STRIDE, 0)
            _normal_pointer(_FLOAT, _STRIDE, _NORMAL_AT)
        _draw_elements(_TRIANGLES, buffers[k, 2], _UINT, 0)
        _pop_matrix()
    if first_clear < len(order):
        _disable(_BLEND)
        _depth_mask(1)
    _disable(_ALPHA_TEST)
    _bind(_ARRAY, 0)
    _bind(_ELEMENTS, 0)
    _disable_array(_VERTICES)
    _disable_array(_NORMALS)
    for i in range(lights):
        _disable(_LIGHT0 + i)


@nb.njit(nogil=True, cache=True)
def _corners(vert, norm, face, face_normal):
    """A mesh as unique (position, normal) rows and the triangles' indices into them."""
    rows = np.empty((3 * len(face), 6), np.float32)
    index = np.empty(3 * len(face), np.uint32)
    normal_of, older = np.empty(len(rows), np.int64), np.empty(len(rows), np.int64)
    newest = np.full(len(vert), -1)
    p, q, flat = np.empty(3, np.float32), np.empty(3, np.float32), np.empty(3, np.float32)
    used = 0
    for f in range(len(face)):
        for i in range(3):
            p[i] = vert[face[f, 1], i] - vert[face[f, 0], i]
            q[i] = vert[face[f, 2], i] - vert[face[f, 0], i]
        for i in range(3):
            flat[i] = p[i - 2] * q[i - 1] - p[i - 1] * q[i - 2]
        length = np.sqrt(flat[0] ** 2 + flat[1] ** 2 + flat[2] ** 2)
        for i in range(3):
            flat[i] = flat[i] / length if length >= mujoco.mjMINVAL else i == 2
        for k in range(3):
            v, n = face[f, k], face_normal[f, k]
            # MuJoCo's own rule: a vertex normal far off its triangle's gives way to it.
            dot = flat[0] * norm[n, 0] + flat[1] * norm[n, 1] + flat[2] * norm[n, 2]
            hard = dot < _MIN_NORMAL_DOT
            row = -1 if hard else newest[v]
            while row >= 0 and normal_of[row] != n:
                row = older[row]
            if row < 0:
                row = used
                used += 1
                for i in range(3):
                    rows[row, i] = vert[v, i]
                    rows[row, 3 + i] = flat[i] if hard else norm[n, i]
                normal_of[row] = -1 if hard else n
                older[row] = newest[v]
                newest[v] = row
            index[3 * f + k] = row
    return rows[:used].copy(), index


def _looks(model: mujoco.MjModel, geoms: np.ndarray) -> np.ndarray:
    """RGBA, specular and shininess per geom, as ``mjv_updateScene`` picks them."""
    material = model.geom_matid[geoms]
    own = (material < 0) | (model.geom_rgba[geoms] != np.float32((0.5, 0.5, 0.5, 1))).any(1)
    looks = np.full((len(geoms), 6), 0.5, np.float32)
    if model.nmat:
        looks[:, :4] = model.mat_rgba[material]
        looks[:, 4] = np.where(material < 0, 0.5, model.mat_specular[material])
        looks[:, 5] = np.where(material < 0, 0.5, model.mat_shininess[material])
    looks[own, :4] = model.geom_rgba[geoms[own]]
    looks[:, 5] *= 128
    return looks


def _plain_mesh_geoms(model: mujoco.MjModel) -> np.ndarray:
    """Mesh geoms the second pass can draw: untextured, matte, and no mesh shared with one
    that is not. Empty where only MuJoCo's own order of drawing gives the right picture."""
    is_mesh = model.geom_type == mujoco.mjtGeom.mjGEOM_MESH
    shown = model.geom_group < _DRAWN_GROUPS
    blended = _looks(model, np.arange(model.ngeom))[:, 3] < 1
    special = np.zeros(model.ngeom, bool)
    if model.nmat:
        fancy = (model.mat_texid >= 0).any(1) | (model.mat_emission > 0)
        special = (model.geom_matid >= 0) & fancy[model.geom_matid]
    taken = is_mesh & ~special & ~np.isin(model.geom_dataid, model.geom_dataid[is_mesh & special])
    if (blended & shown & ~taken).any() or (model.mat_reflectance > 0).any():
        return np.empty(0, np.intp)
    geoms = np.flatnonzero(taken & shown)
    return geoms[np.argsort(model.geom_dataid[geoms], kind="stable")]


class StaticMeshRenderer(mujoco.Renderer):
    """Colour pictures only, of the geom groups MuJoCo shows by default.

    ``hidden`` geoms are never drawn. ``shadows`` says the caller leaves the scene's shadow
    flag on: a mesh casts a shadow only from MuJoCo's own list, so a model with a casting
    light then keeps its lists.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        height: int,
        width: int,
        *,
        hidden: Collection[int] = (),
        shadows: bool = True,
    ):
        super().__init__(model, height=height, width=width)
        self._geoms = np.empty(0, np.intp)
        # Only macOS replays display lists on the CPU.
        if sys.platform != "darwin" or (shadows and model.light_castshadow.any()):
            return
        self._geoms = _plain_mesh_geoms(model)
        self._shown = ~np.isin(self._geoms, list(hidden))
        self._buffers = np.array(self._upload(), np.int32).reshape(-1, 3)
        self._data: mujoco.MjData | None = None

    def _upload(self) -> list[tuple[int, int, int]]:
        m, names = self._model, {}
        for mesh in np.unique(m.geom_dataid[self._geoms]):
            faces = slice(m.mesh_faceadr[mesh], m.mesh_faceadr[mesh] + m.mesh_facenum[mesh])
            rows, index = _corners(
                m.mesh_vert[m.mesh_vertadr[mesh] :][: m.mesh_vertnum[mesh]],
                m.mesh_normal[m.mesh_normaladr[mesh] :][: m.mesh_normalnum[mesh]],
                m.mesh_face[faces],
                m.mesh_facenormal[faces],
            )
            vbo, ibo = (int(b) for b in GL.glGenBuffers(2))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, rows.nbytes, rows, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, ibo)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, index.nbytes, index, GL.GL_STATIC_DRAW)
            names[mesh] = (vbo, ibo, len(index))
            # List 2i is mesh i, list 2i + 1 its convex hull.
            GL.glNewList(self._mjr_context.baseMesh + 2 * int(mesh), GL.GL_COMPILE)
            GL.glEndList()
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
        return [names[mesh] for mesh in m.geom_dataid[self._geoms]]

    def update_scene(self, data, camera=-1, scene_option=None):
        self._data = data
        super().update_scene(data, camera, scene_option)

    def render(self) -> np.ndarray:
        if not len(self._geoms):
            return super().render()
        if self._depth_rendering or self._segmentation_rendering:
            raise NotImplementedError("StaticMeshRenderer draws colour pictures only")
        self._gl_context.make_current()
        mujoco.mjr_render(self._rect, self._scene, self._mjr_context)
        self._draw_meshes()
        out = np.empty((self._height, self._width, 3), np.uint8)
        mujoco.mjr_readPixels(out, None, self._rect, self._mjr_context)
        out[:] = np.flipud(out)
        return out

    def _draw_meshes(self) -> None:
        model, geoms = self._model, self._geoms
        looks = _looks(model, geoms)
        shown = self._shown & (model.geom_group[geoms] < _DRAWN_GROUPS)
        pos = self._data.geom_xpos[geoms]
        opaque = np.flatnonzero(shown & (looks[:, 3] >= 1))
        clear = np.flatnonzero(shown & (looks[:, 3] < 1) & (looks[:, 3] > 0))
        camera = self._scene.camera[0]
        near_first = clear[np.argsort((pos[clear] - camera.pos) @ camera.forward, kind="stable")]
        # MuJoCo blends every clear geom twice, near to far and back again.
        order = np.concatenate([opaque, near_first, near_first[::-1]])
        _draw(
            order,
            len(opaque),
            self._buffers,
            looks,
            pos,
            self._data.geom_xmat[geoms],
            min(self._scene.nlight, 8),
        )
