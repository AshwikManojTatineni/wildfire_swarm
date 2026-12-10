"""
| File: vehicle.py
| Author: Marcelo Jacinto (marcelo.jacinto@tecnico.ulisboa.pt)
| License: BSD-3-Clause. Copyright (c) 2024, Marcelo Jacinto. All rights reserved.
| Description: Vehicle base class ported to the Isaac Sim 6.2 experimental prims API.
"""

import numpy as np
from scipy.spatial.transform import Rotation

import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.prims import Articulation, RigidPrim, XformPrim

from pegasus.simulator.logic.state import State
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface
from pegasus.simulator.logic.vehicle_manager import VehicleManager


class Vehicle:

    def __init__(
        self,
        stage_prefix: str,
        usd_path: str = None,
        init_pos=[0.0, 0.0, 0.0],
        init_orientation=[0.0, 0.0, 0.0, 1.0],
        sensors=[],
        graphical_sensors=[],
        graphs=[],
        backends=[]
    ):
        self._world = PegasusInterface().world
        self._current_stage = self._world.stage
        self._stage_prefix = stage_utils.generate_next_free_path(stage_prefix, prepend_default_prim=False)
        self._usd_file = usd_path
        self._vehicle_name = self._stage_prefix.rpartition("/")[-1]

        stage_utils.add_reference_to_stage(usd_path=self._usd_file, path=self._stage_prefix)
        self._prim = self._current_stage.GetPrimAtPath(self._stage_prefix)
        q = init_orientation
        self._root = XformPrim(
            self._stage_prefix,
            positions=[list(init_pos)],
            orientations=[[q[3], q[0], q[1], q[2]]],
            reset_xform_op_properties=True,
        )

        self._parts = {}
        self._part("/body")
        try:
            self._articulation = Articulation(self._stage_prefix)
        except Exception:
            self._articulation = None
        self._dof_index = {}

        VehicleManager.get_vehicle_manager().add_vehicle(self._stage_prefix, self)
        self._state = State()

        self._world.add_physics_callback(self._stage_prefix + "/state", self.update_state)
        self._world.add_physics_callback(self._stage_prefix + "/update", self.update)
        self._sim_running = False
        self._world.add_timeline_callback(self._stage_prefix + "/start_stop_sim", self.sim_start_stop)

        self._sensors = sensors
        for sensor in self._sensors:
            sensor.initialize(self, PegasusInterface().latitude, PegasusInterface().longitude, PegasusInterface().altitude)
        self._world.add_physics_callback(self._stage_prefix + "/Sensors", self.update_sensors)

        self._graphical_sensors = graphical_sensors
        for graphical_sensor in self._graphical_sensors:
            graphical_sensor.initialize(self)
        self._world.add_render_callback(self._stage_prefix + "/GraphicalSensors", self.update_graphical_sensors)

        self._graphs = graphs
        for graph in self._graphs:
            graph.initialize(self)

        self._backends = backends
        for backend in self._backends:
            backend.initialize(self)
        self._world.add_physics_callback(self._stage_prefix + "/mav_state", self.update_sim_state)

    def __del__(self):
        VehicleManager.get_vehicle_manager().remove_vehicle(self._stage_prefix)

    @property
    def state(self):
        return self._state

    @property
    def vehicle_name(self) -> str:
        return self._vehicle_name

    @property
    def prim_path(self) -> str:
        return self._stage_prefix

    @property
    def name(self) -> str:
        return self._stage_prefix

    @property
    def prim(self):
        return self._prim

    def _part(self, body_part):
        if body_part not in self._parts:
            self._parts[body_part] = RigidPrim(self._stage_prefix + body_part)
        return self._parts[body_part]

    def physics_ready(self):
        return self._part("/body").is_physics_tensor_entity_valid()

    def sim_start_stop(self, event):
        if self._world.is_playing() and not self._sim_running:
            self._sim_running = True
            for sensor in self._sensors:
                sensor.start()
            for graphical_sensor in self._graphical_sensors:
                graphical_sensor.start()
            for backend in self._backends:
                backend.start()
            self.start()

        if self._world.is_stopped() and self._sim_running:
            self._sim_running = False
            self._dof_index = {}
            for sensor in self._sensors:
                sensor.stop()
            for graphical_sensor in self._graphical_sensors:
                graphical_sensor.stop()
            for backend in self._backends:
                backend.stop()
            self.stop()

    def apply_force(self, force, pos=[0.0, 0.0, 0.0], body_part="/body"):
        self._part(body_part).apply_forces_and_torques_at_pos(
            forces=[list(force)], positions=[list(pos)], local_frame=True
        )

    def apply_torque(self, torque, body_part="/body"):
        self._part(body_part).apply_forces_and_torques_at_pos(torques=[list(torque)], local_frame=True)

    def set_joint_velocity(self, joint_name: str, velocity: float):
        if self._articulation is None or not self._articulation.is_physics_tensor_entity_valid():
            return
        if joint_name not in self._dof_index:
            self._dof_index[joint_name] = self._articulation.get_dof_indices(joint_name)
        self._articulation.set_dof_velocities([[velocity]], dof_indices=self._dof_index[joint_name])

    def relative_positions(self, body_parts):
        position, orientation = self._part("/body").get_world_poses()
        p = position.numpy()[0]
        w, x, y, z = orientation.numpy()[0]
        inv = Rotation.from_quat([x, y, z, w]).inv()
        result = []
        for body_part in body_parts:
            child, _ = self._part(body_part).get_world_poses()
            result.append(inv.apply(child.numpy()[0] - p))
        return result

    def update_state(self, dt: float):
        if not self.physics_ready():
            return
        body = self._part("/body")
        position, orientation = body.get_world_poses()
        linear_vel, ang_vel = body.get_velocities()
        position = position.numpy()[0].astype(float)
        w, x, y, z = orientation.numpy()[0].astype(float)
        linear_vel = linear_vel.numpy()[0].astype(float)
        ang_vel = ang_vel.numpy()[0].astype(float)

        linear_acceleration = (linear_vel - self._state.linear_velocity) / dt
        self._state.position = position
        self._state.attitude = np.array([x, y, z, w])
        self._state.linear_velocity = linear_vel
        rot_inv = Rotation.from_quat(self._state.attitude).inv()
        self._state.linear_body_velocity = rot_inv.apply(self._state.linear_velocity)
        self._state.angular_velocity = rot_inv.apply(ang_vel)
        self._state.linear_acceleration = linear_acceleration

    def start(self):
        pass

    def stop(self):
        pass

    def update(self, dt: float):
        pass

    def update_sensors(self, dt: float):
        for sensor in self._sensors:
            sensor_data = sensor.update(self._state, dt)
            if sensor_data is not None:
                for backend in self._backends:
                    backend.update_sensor(sensor.sensor_type, sensor_data)

    def update_graphical_sensors(self, event):
        for sensor in self._graphical_sensors:
            sensor_data = sensor.update(self._state, event.payload["dt"])
            if sensor_data is not None:
                for backend in self._backends:
                    backend.update_graphical_sensor(sensor.sensor_type, sensor_data)

    def update_sim_state(self, dt: float):
        for backend in self._backends:
            backend.update_state(self._state)
