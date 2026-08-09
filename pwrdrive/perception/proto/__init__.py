"""The team's REAL generated protobuf bindings (host-side copy).

These files are byte-copies of ``2026Rebuilt/src/backend/generated/proto/python``
(generated with protoc 34.x + fix-protobuf-imports, exactly as ``infra/pis/backend``'s
runbook regenerates them for the VMs — see that README's "Deploy from scratch" prereq).
They are the SAME bindings the april-server / pos-extrapolator processes import inside
the emulated Pis, so host-side encode/decode is wire-identical by construction.

Do not edit; re-copy from the team repo after regenerating there:

    cp 2026Rebuilt/src/backend/generated/proto/python/sensor/{apriltags,camera_sensor,\
general_sensor_data,imu,inference,lidar,odometry}_pb2.py* pwrdrive/perception/proto/sensor/
    cp 2026Rebuilt/src/backend/generated/proto/python/util/{position,vector}_pb2.py* \
       pwrdrive/perception/proto/util/

The relative imports inside the generated modules (``from ..sensor import ...``) resolve
against THIS package, so the subpackage layout (``sensor/``, ``util/``) must match the
team's generated tree. Requires ``protobuf>=7.34.1`` (the gencode pins the runtime).
"""
