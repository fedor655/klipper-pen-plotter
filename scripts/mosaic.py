"""Stitched overview of the bed in pen coordinates (rough pinhole model, cam.py) -> plotter/mosaic.png.
Good enough (~1-3 mm) to find the sheet edges and magnets."""
import cv2
import _setup  # noqa: F401
import cam

m = cam.mosaic([(x, y) for x in [40, 110, 180] for y in [30, 110, 190]], Z=110, name="mosaic")
for P in range(0, 241, 20):
    c, _ = cam.to_canvas(0, P); cv2.line(m, (int(c), 0), (int(c), m.shape[0]), (0, 200, 0), 1)
    cv2.putText(m, f"Y{P}", (int(c) + 2, 12), 0, 0.35, (0, 150, 0), 1)
    _, r = cam.to_canvas(P, 0); cv2.line(m, (0, int(r)), (m.shape[1], int(r)), (0, 0, 220), 1)
    cv2.putText(m, f"X{P}", (2, int(r) - 2), 0, 0.35, (0, 0, 200), 1)
cv2.imwrite("mosaic_grid.png", m)
