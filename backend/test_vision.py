import numpy as np
import cv2
from app.core.cell_detector import DeadCellDetector, CellVitality
from app.core.trajectory_planner import TrajectoryPlanner

np.random.seed(42)
frame = np.full((480, 640, 3), 60, dtype=np.uint8)
noise = np.random.randint(0, 20, frame.shape, dtype=np.uint8)
frame = cv2.add(frame, noise)

for i in range(8):
    x, y = np.random.randint(80, 560), np.random.randint(80, 400)
    r = np.random.randint(12, 22)
    cv2.circle(frame, (x, y), r, (30, 30, 30), -1)
    cv2.circle(frame, (x, y), r, (80, 80, 80), 2)

for i in range(3):
    x, y = np.random.randint(80, 560), np.random.randint(80, 400)
    r = np.random.randint(6, 14)
    pts = np.array([[x + int(r * np.cos(a) * (1 + 0.3*np.sin(3*a))),
                     y + int(r * np.sin(a) * (0.5 + 0.2*np.cos(2*a)))]
                    for a in np.linspace(0, 2*np.pi, 10, endpoint=False)], dtype=np.int32)
    cv2.fillPoly(frame, [pts], (45, 45, 45))
    cv2.polylines(frame, [pts], True, (100, 100, 100), 1)

detector = DeadCellDetector(min_cell_radius=3)
result = detector.detect(frame)

print(f"Total cells: {len(result.cells)}")
print(f"Dead: {len(result.dead_cells)}")
print(f"Alive: {len(result.alive_cells)}")
print(f"Processing: {result.processing_time_ms:.1f}ms")

for cell in result.cells:
    print(f"  {cell.id}: vitality={cell.vitality.value}, conf={cell.confidence:.2f}, circ={cell.circularity:.3f}, intensity={cell.mean_intensity:.3f}, texture={cell.texture_contrast:.3f}")

print("\n--- Trajectory Planner Test ---")
planner = TrajectoryPlanner()
dead_pos = [(c.id, (c.cx * 1e-6, c.cy * 1e-6, 50e-6)) for c in result.dead_cells]
if dead_pos:
    trajectories = planner.plan_batch_trajectories(dead_pos)
    for t in trajectories:
        print(f"  Cell {t.cell_id}: {len(t.waypoints)} waypoints, dist={t.total_distance*1e6:.1f}um, time={t.estimated_time:.2f}s")
        print(f"    Waste channel: ({t.waste_channel_position[0]*1e6:.0f}, {t.waste_channel_position[1]*1e6:.0f}) um")
else:
    dead_pos = [("test_dead", (50e-6, 30e-6, 50e-6))]
    trajectories = planner.plan_batch_trajectories(dead_pos)
    for t in trajectories:
        print(f"  Cell {t.cell_id}: {len(t.waypoints)} waypoints, dist={t.total_distance*1e6:.1f}um, time={t.estimated_time:.2f}s")
        print(f"    Waste channel: ({t.waste_channel_position[0]*1e6:.0f}, {t.waste_channel_position[1]*1e6:.0f}) um")
