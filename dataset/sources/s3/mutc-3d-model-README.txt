# The model is defined in an east-north-up coordinate system with meters units
# and origin (0, 0, 0) located at:
latitude0 = 39.04977294    # degrees
longitude0 = -85.52924953  # degrees
height0 = 205              # meters above WGS84 ellipsoid

mutc.ply - the full model of the environment at highest resolution. The 
  texturing of the model is done via vertex color, and this model is most-useful
  for rendering camera views with the highest-resolution texture. But, some of
  the 3-D features are a bit noisy in this model. Some elements, such as trees,
  cars, and small objects, have been removed. These additional objects may be
  available upon request.
mutc_coarse.ply - the full model of the environment with lower-resolution, but
  smoother details. The focus is on encoding all of the walking surfaces in the
  scene so that a person detection within a camera can be mapped onto the
  geometry where the person is likely standing or sitting. Objects that could
  cause partial occlusions of the person have been removed so that mapping of
  detections to the ground is not affected.
model_segmentations - folder contains segmentations of elements (e.g., specific
  buildings) from the high-resolution or coarse version of the model.

POC: mevadata@kitware.com
