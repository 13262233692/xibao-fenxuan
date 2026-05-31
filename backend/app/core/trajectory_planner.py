from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class Waypoint:
    x: float
    y: float
    z: float
    dwell_time: float = 0.0


@dataclass
class AcousticTrajectory:
    cell_id: str
    waypoints: List[Waypoint]
    total_distance: float
    estimated_time: float
    waste_channel_position: Tuple[float, float, float]


class TrajectoryPlanner:
    """
    Plans acoustic trajectories to push dead cells into waste channels.

    The strategy generates waypoints along a path from the dead cell's
    current position to the nearest waste channel inlet. At each waypoint,
    the phased array is reconfigured to create a pushing force along
    the trajectory direction.

    Waste channel layout:
    - Channels are positioned at the edges of the microfluidic chamber
    - Default: 4 channels at ±x_max and ±y_max boundaries
    - The planner picks the nearest channel to minimize transport distance

    Trajectory generation:
    1. Identify nearest waste channel
    2. Generate waypoints with smooth Bezier-like path
    3. Add intermediate waypoints to avoid alive cells
    4. Convert waypoints to target positions for phase calculation
    """

    def __init__(
        self,
        chamber_width: float = 200e-6,
        chamber_height: float = 200e-6,
        chamber_depth: float = 100e-6,
        waste_channel_width: float = 30e-6,
        waypoint_spacing: float = 20e-6,
        push_speed: float = 50e-6,
        avoid_alive_cells: bool = True,
        avoidance_radius: float = 30e-6,
    ):
        self.chamber_width = chamber_width
        self.chamber_height = chamber_height
        self.chamber_depth = chamber_depth
        self.waste_channel_width = waste_channel_width
        self.waypoint_spacing = waypoint_spacing
        self.push_speed = push_speed
        self.avoid_alive_cells = avoid_alive_cells
        self.avoidance_radius = avoidance_radius

        self._waste_channels = self._define_waste_channels()

    def _define_waste_channels(self) -> List[Tuple[float, float, float]]:
        hw = self.chamber_width / 2
        hh = self.chamber_height / 2
        z = self.chamber_depth / 2

        return [
            (hw + self.waste_channel_width / 2, 0.0, z),
            (-hw - self.waste_channel_width / 2, 0.0, z),
            (0.0, hh + self.waste_channel_width / 2, z),
            (0.0, -hh - self.waste_channel_width / 2, z),
        ]

    def plan_trajectory(
        self,
        cell_position: Tuple[float, float, float],
        cell_id: str,
        alive_cell_positions: Optional[List[Tuple[float, float, float]]] = None,
    ) -> AcousticTrajectory:
        cx, cy, cz = cell_position

        nearest_channel = self._find_nearest_channel(cx, cy)

        direct_waypoints = self._generate_direct_path(
            cell_position, nearest_channel
        )

        if self.avoid_alive_cells and alive_cell_positions:
            waypoints = self._apply_avoidance(direct_waypoints, alive_cell_positions)
        else:
            waypoints = direct_waypoints

        total_dist = self._compute_total_distance(waypoints)
        estimated_time = total_dist / self.push_speed if self.push_speed > 0 else 0

        return AcousticTrajectory(
            cell_id=cell_id,
            waypoints=waypoints,
            total_distance=total_dist,
            estimated_time=estimated_time,
            waste_channel_position=nearest_channel,
        )

    def plan_batch_trajectories(
        self,
        dead_cell_positions: List[Tuple[str, Tuple[float, float, float]]],
        alive_cell_positions: Optional[List[Tuple[float, float, float]]] = None,
    ) -> List[AcousticTrajectory]:
        sorted_cells = sorted(
            dead_cell_positions,
            key=lambda item: self._distance_to_nearest_channel(item[1][0], item[1][1]),
        )

        trajectories = []
        occupied_waypoints: List[Tuple[float, float, float]] = []

        for cell_id, pos in sorted_cells:
            trajectory = self.plan_trajectory(
                pos, cell_id, alive_cell_positions
            )

            for wp in trajectory.waypoints:
                occupied_waypoints.append((wp.x, wp.y, wp.z))

            if alive_cell_positions is None:
                alive_cell_positions = []
            alive_cell_positions = list(alive_cell_positions) + occupied_waypoints

            trajectories.append(trajectory)

        return trajectories

    def _find_nearest_channel(self, x: float, y: float) -> Tuple[float, float, float]:
        min_dist = float('inf')
        nearest = self._waste_channels[0]

        for ch in self._waste_channels:
            dist = np.sqrt((x - ch[0]) ** 2 + (y - ch[1]) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest = ch

        return nearest

    def _distance_to_nearest_channel(self, x: float, y: float) -> float:
        ch = self._find_nearest_channel(x, y)
        return np.sqrt((x - ch[0]) ** 2 + (y - ch[1]) ** 2)

    def _generate_direct_path(
        self,
        start: Tuple[float, float, float],
        end: Tuple[float, float, float],
    ) -> List[Waypoint]:
        sx, sy, sz = start
        ex, ey, ez = end

        dx = ex - sx
        dy = ey - sy
        dz = ez - sz
        total_dist = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

        if total_dist < 1e-9:
            return [Waypoint(x=sx, y=sy, z=sz)]

        n_waypoints = max(2, int(np.ceil(total_dist / self.waypoint_spacing)))

        waypoints = []
        for i in range(n_waypoints + 1):
            t = i / n_waypoints

            t_smooth = t * t * (3 - 2 * t)

            px = sx + dx * t_smooth
            py = sy + dy * t_smooth
            pz = sz + dz * t_smooth

            dwell = 0.1 if 0 < i < n_waypoints else 0.0

            waypoints.append(Waypoint(x=px, y=py, z=pz, dwell_time=dwell))

        return waypoints

    def _apply_avoidance(
        self,
        waypoints: List[Waypoint],
        obstacles: List[Tuple[float, float, float]],
    ) -> List[Waypoint]:
        if not obstacles:
            return waypoints

        adjusted = []
        for wp in waypoints:
            fx, fy = 0.0, 0.0

            for ox, oy, oz in obstacles:
                dx = wp.x - ox
                dy = wp.y - oy
                dist = np.sqrt(dx ** 2 + dy ** 2)

                if dist < self.avoidance_radius and dist > 1e-10:
                    strength = (self.avoidance_radius - dist) / self.avoidance_radius
                    fx += (dx / dist) * strength * self.avoidance_radius * 0.5
                    fy += (dy / dist) * strength * self.avoidance_radius * 0.5

            new_x = wp.x + fx
            new_y = wp.y + fy

            hw = self.chamber_width / 2
            hh = self.chamber_height / 2
            new_x = np.clip(new_x, -hw, hw)
            new_y = np.clip(new_y, -hh, hh)

            adjusted.append(Waypoint(
                x=float(new_x),
                y=float(new_y),
                z=wp.z,
                dwell_time=wp.dwell_time,
            ))

        return adjusted

    def _compute_total_distance(self, waypoints: List[Waypoint]) -> float:
        total = 0.0
        for i in range(1, len(waypoints)):
            dx = waypoints[i].x - waypoints[i - 1].x
            dy = waypoints[i].y - waypoints[i - 1].y
            dz = waypoints[i].z - waypoints[i - 1].z
            total += np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        return total

    def waypoints_to_target_sequence(
        self,
        trajectory: AcousticTrajectory,
    ) -> List[Tuple[float, float, float]]:
        return [(wp.x, wp.y, wp.z) for wp in trajectory.waypoints]
