"""
| File: world.py
| License: BSD-3-Clause. Derived from the Pegasus Simulator by Marcelo Jacinto.
| Description: World facade over the Isaac Sim 6.2 simulation and rendering managers.
"""

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.rendering_manager import RenderingEvent, RenderingManager
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager


class _RenderEvent:
    def __init__(self, dt):
        self.payload = {"dt": dt}


class World:
    _instance = None

    def __init__(self, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0, stage_units_in_meters=1.0, device="cpu", **kwargs):
        World._instance = self
        self._physics_dt = physics_dt
        self._rendering_dt = rendering_dt
        self._units = stage_units_in_meters
        self._device = device
        self._physics = {}
        self._render = {}
        self._timeline = {}
        self.initialize_simulation_context()

    @classmethod
    def instance(cls):
        return cls._instance

    @property
    def stage(self):
        return stage_utils.get_current_stage(backend="usd")

    def get_physics_dt(self):
        return self._physics_dt

    def get_rendering_dt(self):
        return self._rendering_dt

    @property
    def current_time(self):
        return SimulationManager.get_simulation_time()

    def initialize_simulation_context(self):
        stage_utils.set_stage_units(meters_per_unit=self._units)
        SimulationManager.setup_simulation(dt=self._physics_dt, device=self._device)
        RenderingManager.set_dt(self._rendering_dt)

    async def initialize_simulation_context_async(self):
        self.initialize_simulation_context()

    def add_physics_callback(self, name, callback_fn):
        self.remove_physics_callback(name)
        self._physics[name] = SimulationManager.register_callback(
            lambda dt, context: callback_fn(dt), SimulationEvent.PHYSICS_POST_STEP
        )

    def remove_physics_callback(self, name):
        uid = self._physics.pop(name, None)
        if uid is not None:
            SimulationManager.deregister_callback(uid)

    def physics_callback_exists(self, name):
        return name in self._physics

    def add_render_callback(self, name, callback_fn):
        self.remove_render_callback(name)
        dt = self._rendering_dt
        self._render[name] = RenderingManager.register_callback(
            RenderingEvent.NEW_FRAME, callback=lambda event: callback_fn(_RenderEvent(dt))
        )

    def remove_render_callback(self, name):
        uid = self._render.pop(name, None)
        if uid is not None:
            RenderingManager.deregister_callback(uid)

    def add_timeline_callback(self, name, callback_fn):
        self.remove_timeline_callback(name)
        events = (SimulationEvent.SIMULATION_STARTED, SimulationEvent.SIMULATION_RESUMED, SimulationEvent.SIMULATION_STOPPED)
        self._timeline[name] = [SimulationManager.register_callback(lambda event: callback_fn(event), e) for e in events]

    def remove_timeline_callback(self, name):
        for uid in self._timeline.pop(name, []):
            SimulationManager.deregister_callback(uid)

    def clear_all_callbacks(self):
        for name in list(self._physics):
            self.remove_physics_callback(name)
        for name in list(self._render):
            self.remove_render_callback(name)
        for name in list(self._timeline):
            self.remove_timeline_callback(name)

    def clear(self):
        self.clear_all_callbacks()

    def is_playing(self):
        return app_utils.is_playing()

    def is_stopped(self):
        return app_utils.is_stopped()

    def play(self):
        app_utils.play()
        app_utils.update_app()

    def pause(self):
        app_utils.pause()

    def stop(self):
        app_utils.stop()
        app_utils.update_app()

    def reset(self):
        if not app_utils.is_stopped():
            self.stop()
        self.play()

    def step(self, render=True):
        if render:
            app_utils.update_app()
        else:
            SimulationManager.step(steps=1)

    def render(self):
        RenderingManager.render()

    async def play_async(self):
        self.play()

    async def stop_async(self):
        self.stop()

    async def reset_async(self):
        self.reset()
