"""Asset conversion pipeline: GLB (CAD exports) -> per-group OBJ meshes + manifest.

See `pwrdrive.assets.pipeline` for the CLI entry point:

    uv run python -m pwrdrive.assets.pipeline

Key facts baked into this package (from docs/ground_truth/glb_inventory.md):

- Robot-Full.glb requires KHR_draco_mesh_compression + KHR_mesh_quantization.
  Stock loaders (trimesh, naive pygltflib reads) silently return garbage for it.
  We decode Draco with DracoPy and manually dequantize normalized int16
  positions (value / 32767.0) before applying node transforms.
- field-2026.glb is plain float32 glTF with no extensions.
- field-2026.glb is Y-up (glTF convention); MuJoCo is Z-up. Field geometry is
  converted with (x, y, z) -> (x, -z, y) plus the WPILib blue-corner shift.
- Robot-Full.glb is ALREADY Z-up in its world frame (verified: bumper ring in
  the X-Y plane, turret axis maps to world -Z) and gets the identity transform.

Import `pwrdrive.assets.pipeline` directly for the `run()` API (kept lazy here
so `python -m pwrdrive.assets.pipeline` does not double-import the module).
"""
