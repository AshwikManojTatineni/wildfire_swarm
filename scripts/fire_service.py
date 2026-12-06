import argparse
import time

import numpy as np

HEAT_FLUX_FULL = 83.0
RADIANT_FRACTION = 0.3
SURFACE_HRR = 500.0
TREE_FUEL = 1.5
COST_WINDOW = 60
SMOKE_YIELD = 1.5e-3
SMOKE_LIFE = 30.0


class FireService:
    def __init__(self, n, cell, size, ground, trees, wind, flame_offset=1.0):
        self.n, self.cell, self.size = n, cell, size
        self.ground = np.asarray(ground, dtype=np.float64).reshape(n, n)
        self.fuel = 1.0 + TREE_FUEL * np.asarray(trees, dtype=np.float64).reshape(n, n)
        self.wind = np.asarray(wind, dtype=np.float64)
        self.cost = np.zeros((n, n))
        self.smoke = np.zeros((n, n))
        self.dose = None
        self.t = None
        d = (np.arange(2 * n) - n) * cell
        r2 = d[:, None] ** 2 + d[None, :] ** 2 + flame_offset**2
        self.kernel = np.fft.rfft2(np.fft.ifftshift(RADIANT_FRACTION / (4.0 * np.pi * r2)))

    def hrr(self, intensity):
        return SURFACE_HRR * self.cell**2 * self.fuel * np.clip(intensity, 0.0, 1.0)

    def flame_height(self, q):
        return np.clip(0.235 * np.power(q, 0.4) - 1.02 * self.cell, 0.0, None) * (q > 0)

    def heat_flux(self, q):
        n = self.n
        pad = np.zeros((2 * n, 2 * n))
        pad[:n, :n] = q
        return np.clip(np.fft.irfft2(np.fft.rfft2(pad) * self.kernel, s=pad.shape)[:n, :n], 0.0, None)

    def advect(self, field, dt):
        n = self.n
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        x = np.clip(i - self.wind[0] * dt / self.cell, 0, n - 1.001)
        y = np.clip(j - self.wind[1] * dt / self.cell, 0, n - 1.001)
        i0, j0 = x.astype(int), y.astype(int)
        u, v = x - i0, y - j0
        out = ((1 - u) * (1 - v) * field[i0, j0] + u * (1 - v) * field[i0 + 1, j0]
               + (1 - u) * v * field[i0, j0 + 1] + u * v * field[i0 + 1, j0 + 1])
        blur = out.copy()
        near = out[:-2, 1:-1] + out[2:, 1:-1] + out[1:-1, :-2] + out[1:-1, 2:]
        blur[1:-1, 1:-1] = 0.6 * out[1:-1, 1:-1] + 0.1 * near
        return blur

    def sample(self, field, xy):
        k = np.floor((np.asarray(xy) + self.size / 2) / self.cell).astype(int)
        inside = ((k >= 0) & (k < self.n)).all(axis=-1)
        k = np.clip(k, 0, self.n - 1)
        return np.where(inside, field[k[..., 0], k[..., 1]], 0.0)

    def step(self, t, intensity, robots_xy):
        dt = 0.0 if self.t is None else max(t - self.t, 0.0)
        self.t = t
        q = self.hrr(intensity)
        flux = self.heat_flux(q)
        alpha = 2.0 / (COST_WINDOW + 1)
        self.cost += alpha * (np.clip(flux / HEAT_FLUX_FULL * 100.0, 0.0, 100.0) - self.cost)
        self.smoke = self.advect(self.smoke, dt) * np.exp(-dt / SMOKE_LIFE) + SMOKE_YIELD * q * dt
        robot_flux = self.sample(flux, robots_xy)
        if self.dose is None or len(self.dose) != len(robot_flux):
            self.dose = np.zeros(len(robot_flux))
        self.dose += robot_flux * dt
        return {
            "t": t,
            "cost": self.cost.astype(np.uint8),
            "smoke": (1.0 - np.exp(-self.smoke)).astype(np.float16),
            "flame": self.flame_height(q).astype(np.float16),
            "flux": robot_flux.astype(np.float32),
            "dose": self.dose.astype(np.float32),
        }


def serve(port, authkey):
    from multiprocessing.connection import Listener

    with Listener(("127.0.0.1", port), authkey=authkey) as listener, listener.accept() as conn:
        service = None
        while True:
            kind, msg = conn.recv()
            if kind == "stop":
                break
            if kind == "init":
                service = FireService(**msg)
                wind = service.wind.tolist()
                print(f"[FIRE-SERVICE] {service.n}x{service.n} cells of {service.cell} m, wind {wind} m/s", flush=True)
                continue
            start = time.perf_counter()
            out = service.step(msg["t"], msg["intensity"], msg["robots"])
            out["compute_ms"] = 1000.0 * (time.perf_counter() - start)
            conn.send(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fire heat-flux, smoke and dose service.")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--authkey", type=str, default="ncr-fire")
    args = parser.parse_args()
    serve(args.port, args.authkey.encode())
