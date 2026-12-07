import numpy as np

TRUNK_RATIO = {"birch": 0.020, "spruce": 0.035, "pine": 0.028}


def components(faces, n_verts):
    label = np.arange(n_verts)
    while True:
        new = label.copy()
        np.minimum.at(new, faces.reshape(-1), np.repeat(label[faces].min(axis=1), 3))
        new = new[new]
        if (new == label).all():
            return label[faces[:, 0]]
        label = new


def split_scene(verts, faces):
    face_label = components(faces, len(verts))
    ids, counts = np.unique(face_label, return_counts=True)
    ground_id = ids[counts.argmax()]
    trees, rocks = [], []
    for c in ids:
        if c == ground_id:
            continue
        f = faces[face_label == c]
        v = verts[np.unique(f)]
        z0, z1 = float(v[:, 2].min()), float(v[:, 2].max())
        xy = v[:, :2].mean(axis=0)
        r = float(np.linalg.norm(v[:, :2] - xy, axis=1).max())
        if z1 - z0 > 2.0:
            h = z1 - z0 - 0.2
            species = min(TRUNK_RATIO, key=lambda k: abs(r / h - TRUNK_RATIO[k]))
            trees.append((species, xy, z0 + 0.2, h, r))
        else:
            rocks.append((f, xy, z0, r))
    return faces[face_label == ground_id], trees, rocks


def ground_lookup(verts, ground_faces):
    g = verts[np.unique(ground_faces)]
    xs = np.unique(np.round(g[:, 0], 4))
    step = float(np.diff(xs).min())
    lo = g[:, :2].min(axis=0)
    idx = np.round((g[:, :2] - lo) / step).astype(int)
    grid = np.zeros(idx.max(axis=0) + 1)
    grid[idx[:, 0], idx[:, 1]] = g[:, 2]

    def height(xy):
        k = np.clip(np.round((xy - lo) / step).astype(int), 0, np.array(grid.shape) - 1)
        return grid[k[:, 0], k[:, 1]]

    return height


def label_grid(mask):
    n, m = mask.shape
    label = np.where(mask, np.arange(n * m).reshape(n, m), -1)
    big = n * m
    while True:
        cur = np.where(mask, label, big)
        best = cur.copy()
        best[1:] = np.minimum(best[1:], cur[:-1])
        best[:-1] = np.minimum(best[:-1], cur[1:])
        best[:, 1:] = np.minimum(best[:, 1:], cur[:, :-1])
        best[:, :-1] = np.minimum(best[:, :-1], cur[:, 1:])
        best = np.where(mask, best, -1)
        if (best == label).all():
            return label
        label = best


def fire_zones(heat, centers, thr):
    label = label_grid(heat > thr)
    zones = []
    for z in np.unique(label[label >= 0]):
        cells = label == z
        w = heat[cells]
        zones.append((centers[cells], w, (centers[cells] * w[:, None]).sum(0) / w.sum()))
    return zones


NEIGHBOURS = [(sx, sy) for sx in (-1, 0, 1) for sy in (-1, 0, 1) if sx or sy]


def mirror_xy(xy, sx, sy, half):
    out = np.array(xy, dtype=np.float32, copy=True)
    if sx:
        out[..., 0] = sx * 2 * half - out[..., 0]
    if sy:
        out[..., 1] = sy * 2 * half - out[..., 1]
    return out


def surround_ground(verts, ground_faces, half, ring):
    vs, fs, offset = [verts], [ground_faces], len(verts)
    for sx, sy in NEIGHBOURS:
        v = verts.copy()
        v[:, :2] = mirror_xy(verts[:, :2], sx, sy, half)
        f = ground_faces[:, ::-1] if bool(sx) != bool(sy) else ground_faces
        centre = v[f].mean(axis=1)[:, :2]
        f = f[(np.abs(centre) < half + ring).all(axis=1)]
        vs.append(v)
        fs.append(f + offset)
        offset += len(v)
    return np.concatenate(vs), np.concatenate(fs)


def surround_items(items, half, ring):
    out = list(items)
    for sx, sy in NEIGHBOURS:
        for item in items:
            xy = mirror_xy(item[1], sx, sy, half)
            if (np.abs(xy) < half + ring).all():
                out.append((item[0], xy, *item[2:]))
    return out
