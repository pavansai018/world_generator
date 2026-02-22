import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox

# ----------------------------
# Config defaults (edit freely)
# ----------------------------
DEFAULT_CANVAS_W = 900
DEFAULT_CANVAS_H = 600

DEFAULT_RESOLUTION_M_PER_PX = 0.05   # Nav2 map resolution (m/pixel)
DEFAULT_WALL_THICKNESS_PX = 6        # How thick walls are rasterized in the PGM
DEFAULT_WALL_HEIGHT_M = 1.0          # Gazebo wall height (meters)
DEFAULT_WALL_Z_M = DEFAULT_WALL_HEIGHT_M / 2.0  # wall center z
DEFAULT_GROUND_Z_M = 0.0

# PGM values (Nav2 standard-ish)
PGM_OCCUPIED = 0
PGM_FREE = 254

# Merge settings (how aggressively we merge)
MERGE_MIN_RECT_AREA_PX = 12  # ignore tiny blobs


# ----------------------------
# Geometry helpers
# ----------------------------
def dist_point_to_segment(px, py, x1, y1, x2, y2):
    """Distance from point (px,py) to segment (x1,y1)-(x2,y2) in pixels."""
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / (dx*dx + dy*dy)
    t = max(0.0, min(1.0, t))
    cx = x1 + t * dx
    cy = y1 + t * dy
    return math.hypot(px - cx, py - cy)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def compute_crop_bbox(segments, canvas_w, canvas_h, margin_px=60):
    xs = []
    ys = []
    for (x1, y1, x2, y2) in segments:
        xs += [x1, x2]
        ys += [y1, y2]

    min_x = max(0, min(xs) - margin_px)
    max_x = min(canvas_w - 1, max(xs) + margin_px)
    min_y = max(0, min(ys) - margin_px)
    max_y = min(canvas_h - 1, max(ys) + margin_px)

    crop_w = max_x - min_x + 1
    crop_h = max_y - min_y + 1
    return min_x, min_y, crop_w, crop_h

# ----------------------------
# Rasterization (segments -> occupancy grid)
# ----------------------------
def draw_thick_line_on_grid(grid, x1, y1, x2, y2, thickness_px):
    """
    grid: list[list[int]] occupancy (0/1) indexed grid[y][x]
    Coordinates in pixel space (same as grid).
    Draw using simple sampling along the segment + disk stamping.
    """
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0

    length = math.hypot(x2 - x1, y2 - y1)
    steps = max(1, int(length * 2))  # oversample a bit
    r = max(1, thickness_px // 2)

    for i in range(steps + 1):
        t = i / steps
        x = x1 + (x2 - x1) * t
        y = y1 + (y2 - y1) * t
        cx = int(round(x))
        cy = int(round(y))

        y_min = clamp(cy - r, 0, h - 1)
        y_max = clamp(cy + r, 0, h - 1)
        x_min = clamp(cx - r, 0, w - 1)
        x_max = clamp(cx + r, 0, w - 1)

        rr = r * r
        for yy in range(y_min, y_max + 1):
            dy = yy - cy
            for xx in range(x_min, x_max + 1):
                dx = xx - cx
                if dx*dx + dy*dy <= rr:
                    grid[yy][xx] = 1  # occupied


def segments_to_occupancy(segments, w, h, thickness_px):
    """Return occupancy grid with 1=occupied, 0=free."""
    grid = [[0 for _ in range(w)] for _ in range(h)]
    for (x1, y1, x2, y2) in segments:
        draw_thick_line_on_grid(grid, x1, y1, x2, y2, thickness_px)
    return grid

def segments_to_occupancy_cropped(segments, crop_x, crop_y, crop_w, crop_h, thickness_px):
    grid = [[0 for _ in range(crop_w)] for _ in range(crop_h)]
    for (x1, y1, x2, y2) in segments:
        # shift into cropped frame
        draw_thick_line_on_grid(grid,
                                x1 - crop_x, y1 - crop_y,
                                x2 - crop_x, y2 - crop_y,
                                thickness_px)
    return grid
# ----------------------------
# Occupancy -> Rectangles (for Gazebo wall boxes)
# Simple greedy rectangle merging:
# - Find runs in each row, try to extend vertically if runs match.
# ----------------------------
def occupancy_to_rects(grid):
    """
    grid[y][x] where 1=occupied
    returns list of rectangles: (x, y, w, h) in pixel coords,
    where (x,y) is top-left in image coords (y downward).
    """
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0

    # Step 1: find horizontal runs per row
    runs = []  # runs[y] = list of (x_start, x_end_inclusive)
    for y in range(h):
        row_runs = []
        x = 0
        while x < w:
            if grid[y][x] == 1:
                xs = x
                while x < w and grid[y][x] == 1:
                    x += 1
                xe = x - 1
                row_runs.append((xs, xe))
            else:
                x += 1
        runs.append(row_runs)

    # Step 2: merge runs vertically if identical x-range
    rects = []
    active = {}  # key=(xs,xe) -> (x, y_start, height)

    for y in range(h):
        current_keys = set(runs[y])

        # close active that don't continue
        to_close = [k for k in active.keys() if k not in current_keys]
        for k in to_close:
            xs, xe = k
            x, y0, hh = active[k]
            ww = xe - xs + 1
            if ww * hh >= MERGE_MIN_RECT_AREA_PX:
                rects.append((x, y0, ww, hh))
            del active[k]

        # extend or start
        for (xs, xe) in runs[y]:
            if (xs, xe) in active:
                x, y0, hh = active[(xs, xe)]
                active[(xs, xe)] = (x, y0, hh + 1)
            else:
                active[(xs, xe)] = (xs, y, 1)

    # close remaining
    for (xs, xe), (x, y0, hh) in list(active.items()):
        ww = xe - xs + 1
        if ww * hh >= MERGE_MIN_RECT_AREA_PX:
            rects.append((x, y0, ww, hh))

    return rects


# ----------------------------
# File writers (PGM / YAML / SDF)
# ----------------------------
def write_pgm(path, grid):
    """
    grid[y][x] where 1=occupied, 0=free
    Write binary PGM (P5). Nav2 expects top-left origin in image.
    """
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    header = f"P5\n{w} {h}\n255\n".encode("ascii")

    # Convert to bytes: occupied->0, free->254
    data = bytearray()
    for y in range(h):
        for x in range(w):
            data.append(PGM_OCCUPIED if grid[y][x] == 1 else PGM_FREE)

    with open(path, "wb") as f:
        f.write(header)
        f.write(data)


def write_yaml(path, image_filename, resolution, origin_xy):
    """
    origin_xy is (origin_x, origin_y) in meters for bottom-left of the map.
    """
    origin_x, origin_y = origin_xy
    content = f"""image: {image_filename}
mode: trinary
resolution: {resolution}
origin: [{origin_x:.6f}, {origin_y:.6f}, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.196
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def write_world_sdf(path, rects_px, canvas_w, canvas_h, resolution_m_per_px,
                    wall_height_m=DEFAULT_WALL_HEIGHT_M):
    """
    Convert pixel rectangles to Gazebo SDF wall boxes.
    Coordinate convention:
      - Canvas/image: (0,0) top-left, +x right, +y down
      - World: we place map center at (0,0) with +x right, +y up
    """
    # Map dimensions in meters
    map_w_m = canvas_w * resolution_m_per_px
    map_h_m = canvas_h * resolution_m_per_px

    def px_rect_to_world_box(x_px, y_px, w_px, h_px):
        # Convert rectangle center from image coords to world coords
        # image center (canvas_w/2, canvas_h/2) -> world (0,0)
        cx_px = x_px + w_px / 2.0
        cy_px = y_px + h_px / 2.0

        cx_m = (cx_px - canvas_w / 2.0) * resolution_m_per_px
        cy_m = (canvas_h / 2.0 - cy_px) * resolution_m_per_px  # flip y

        sx_m = max(0.02, w_px * resolution_m_per_px)
        sy_m = max(0.02, h_px * resolution_m_per_px)
        sz_m = wall_height_m
        return (cx_m, cy_m, DEFAULT_WALL_Z_M, sx_m, sy_m, sz_m)

    # SDF world (Gazebo Harmonic compatible)
    models_xml = []
    for i, (x, y, w, h) in enumerate(rects_px):
        cx, cy, cz, sx, sy, sz = px_rect_to_world_box(x, y, w, h)
        models_xml.append(f"""
    <model name="wall_{i}">
      <static>true</static>
      <pose>{cx:.6f} {cy:.6f} {cz:.6f} 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry>
            <box>
              <size>{sx:.6f} {sy:.6f} {sz:.6f}</size>
            </box>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <box>
              <size>{sx:.6f} {sy:.6f} {sz:.6f}</size>
            </box>
          </geometry>
          <material>
            <ambient>0.7 0.7 0.7 1</ambient>
            <diffuse>0.7 0.7 0.7 1</diffuse>
          </material>
        </visual>
      </link>
    </model>
""")

    sdf = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="maze_world">
    <gravity>0 0 -9.8</gravity>

    <!-- Simple ground plane -->
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>{map_w_m:.6f} {map_h_m:.6f}</size>
            </plane>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>{map_w_m:.6f} {map_h_m:.6f}</size>
            </plane>
          </geometry>
          <material>
            <ambient>0.2 0.2 0.2 1</ambient>
            <diffuse>0.2 0.2 0.2 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    {''.join(models_xml)}

  </world>
</sdf>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(sdf)

def write_world_sdf_from_segments(path, segments_px, canvas_w, canvas_h, resolution_m_per_px,
                                 wall_thickness_px, wall_height_m=DEFAULT_WALL_HEIGHT_M):
    map_w_m = canvas_w * resolution_m_per_px
    map_h_m = canvas_h * resolution_m_per_px
    thickness_m = max(0.02, wall_thickness_px * resolution_m_per_px)

    def px_to_world(px, py):
        x_m = (px - canvas_w / 2.0) * resolution_m_per_px
        y_m = (canvas_h / 2.0 - py) * resolution_m_per_px
        return x_m, y_m

    models_xml = []
    for i, (x1, y1, x2, y2) in enumerate(segments_px):
        wx1, wy1 = px_to_world(x1, y1)
        wx2, wy2 = px_to_world(x2, y2)

        cx = (wx1 + wx2) / 2.0
        cy = (wy1 + wy2) / 2.0
        length = math.hypot(wx2 - wx1, wy2 - wy1)
        if length < 1e-6:
            continue

        yaw = math.atan2((wy2 - wy1), (wx2 - wx1))
        sx = max(0.02, length)
        sy = thickness_m
        sz = wall_height_m
        cz = wall_height_m / 2.0

        models_xml.append(f"""
    <model name="wall_{i}">
      <static>true</static>
      <pose>{cx:.6f} {cy:.6f} {cz:.6f} 0 0 {yaw:.6f}</pose>
      <link name="link">
        <collision name="collision">
          <geometry>
            <box>
              <size>{sx:.6f} {sy:.6f} {sz:.6f}</size>
            </box>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <box>
              <size>{sx:.6f} {sy:.6f} {sz:.6f}</size>
            </box>
          </geometry>
          <material>
            <ambient>0 0 0 1</ambient>
            <diffuse>0 0 0 1</diffuse>
            <specular>0 0 0 1</specular>
          </material>
        </visual>
      </link>
    </model>
""")

    sdf = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="maze_world">
    <physics type="ode">
      <real_time_update_rate>1000.0</real_time_update_rate>
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
      <ode>
        <solver>
          <type>quick</type>
          <iters>150</iters>
          <precon_iters>0</precon_iters>
          <sor>1.400000</sor>
          <use_dynamic_moi_rescaling>1</use_dynamic_moi_rescaling>
        </solver>
        <constraints>
          <cfm>0.00001</cfm>
          <erp>0.2</erp>
          <contact_max_correcting_vel>2000.000000</contact_max_correcting_vel>
          <contact_surface_layer>0.01000</contact_surface_layer>
        </constraints>
      </ode>
    </physics>
        <plugin
      filename="gz-sim-physics-system"
      name="gz::sim::systems::Physics">
    </plugin>
    <plugin
      filename="gz-sim-user-commands-system"
      name="gz::sim::systems::UserCommands">
    </plugin>
    <plugin
      filename="gz-sim-scene-broadcaster-system"
      name="gz::sim::systems::SceneBroadcaster">
    </plugin>
    <plugin
      filename="gz-sim-sensors-system"
      name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin
      filename="gz-sim-imu-system"
      name="gz::sim::systems::Imu">
    </plugin>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>{map_w_m:.6f} {map_h_m:.6f}</size>
            </plane>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>{map_w_m:.6f} {map_h_m:.6f}</size>
            </plane>
          </geometry>
        <material>
            <ambient>1 1 1 1</ambient>
            <diffuse>1 1 1 1</diffuse>
            <specular>0 0 0 1</specular>
            <emissive>0.5 0.5 0.5 1</emissive>
         </material>
        </visual>
      </link>
    </model>

    {''.join(models_xml)}

  </world>
</sdf>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(sdf)
# ----------------------------
# Tkinter App
# ----------------------------
class MazeEditorApp:
    def __init__(self, root):
        self.root = root
        root.title("Tkinter Maze → Nav2 Map + Gazebo Harmonic World")

        self.canvas_w = DEFAULT_CANVAS_W
        self.canvas_h = DEFAULT_CANVAS_H
        self.resolution = DEFAULT_RESOLUTION_M_PER_PX
        self.wall_thickness = DEFAULT_WALL_THICKNESS_PX
        self.wall_height_m = DEFAULT_WALL_HEIGHT_M

        # Segments stored as list of dicts: {id, x1,y1,x2,y2}
        self.segments = []
        self.selected_idx = None

        self.mode = tk.StringVar(value="draw")  # draw/select
        self.status = tk.StringVar(value="Draw mode: drag to create a wall segment.")

        self._build_ui()
        self._bind_events()

        # drawing state
        self._temp_line_id = None
        self._start_x = None
        self._start_y = None
        self._drag_last = None

    def _build_ui(self):
        top = tk.Frame(self.root)
        top.pack(fill="x")

        tk.Radiobutton(top, text="Draw", variable=self.mode, value="draw",
                       command=self._mode_changed).pack(side="left", padx=6)
        tk.Radiobutton(top, text="Select/Move", variable=self.mode, value="select",
                       command=self._mode_changed).pack(side="left", padx=6)

        tk.Button(top, text="Delete Selected (Del)", command=self.delete_selected).pack(side="left", padx=6)
        tk.Button(top, text="Clear All", command=self.clear_all).pack(side="left", padx=6)
        tk.Button(top, text="Export (PGM+YAML+SDF)", command=self.export_all).pack(side="right", padx=6)

        self.canvas = tk.Canvas(self.root, width=self.canvas_w, height=self.canvas_h, bg="#111")
        self.canvas.pack(fill="both", expand=False, padx=10, pady=10)

        bottom = tk.Frame(self.root)
        bottom.pack(fill="x")

        tk.Label(bottom, text="Resolution (m/px):").pack(side="left", padx=6)
        self.res_entry = tk.Entry(bottom, width=8)
        self.res_entry.insert(0, str(self.resolution))
        self.res_entry.pack(side="left")

        tk.Label(bottom, text="Wall thickness (px):").pack(side="left", padx=6)
        self.th_entry = tk.Entry(bottom, width=6)
        self.th_entry.insert(0, str(self.wall_thickness))
        self.th_entry.pack(side="left")

        tk.Label(bottom, text="Wall height (m):").pack(side="left", padx=6)
        self.wh_entry = tk.Entry(bottom, width=6)
        self.wh_entry.insert(0, str(self.wall_height_m))
        self.wh_entry.pack(side="left")

        tk.Label(bottom, text="Target map max (m):").pack(side="left", padx=6)
        self.target_entry = tk.Entry(bottom, width=6)
        self.target_entry.insert(0, "10")   # default: 10m
        self.target_entry.pack(side="left")

        tk.Label(self.root, textvariable=self.status, anchor="w").pack(fill="x", padx=10, pady=(0, 10))

        # help text
        help_text = (
            "Controls:\n"
            "  Draw: click-drag to create a line segment.\n"
            "  Select/Move: click near a line to select, drag to move it.\n"
            "  Delete: Del key or button.\n"
        )
        tk.Label(self.root, text=help_text, fg="#aaa", bg="#222", justify="left").pack(fill="x", padx=10, pady=(0, 10))

    def _bind_events(self):
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        self.root.bind("<Delete>", lambda e: self.delete_selected())

    def _mode_changed(self):
        if self.mode.get() == "draw":
            self.status.set("Draw mode: drag to create a wall segment.")
        else:
            self.status.set("Select/Move mode: click near a line to select, drag to move.")

    def add_segment(self, x1, y1, x2, y2):
        line_id = self.canvas.create_line(x1, y1, x2, y2, fill="#f5f5f5", width=3)
        self.segments.append({"id": line_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2})

    def redraw_segment(self, idx):
        s = self.segments[idx]
        self.canvas.coords(s["id"], s["x1"], s["y1"], s["x2"], s["y2"])

    def set_selected(self, idx):
        # reset all
        for i, s in enumerate(self.segments):
            self.canvas.itemconfig(s["id"], fill="#f5f5f5", width=3)
        self.selected_idx = idx
        if idx is not None:
            self.canvas.itemconfig(self.segments[idx]["id"], fill="#00ffd5", width=4)

    def find_nearest_segment(self, x, y, max_dist=10):
        best = None
        best_d = 1e9
        for i, s in enumerate(self.segments):
            d = dist_point_to_segment(x, y, s["x1"], s["y1"], s["x2"], s["y2"])
            if d < best_d and d <= max_dist:
                best = i
                best_d = d
        return best

    # --- Events ---
    def on_mouse_down(self, event):
        x, y = event.x, event.y
        if self.mode.get() == "draw":
            self._start_x, self._start_y = x, y
            self._temp_line_id = self.canvas.create_line(x, y, x, y, fill="#888", dash=(4, 3), width=2)
        else:
            idx = self.find_nearest_segment(x, y)
            self.set_selected(idx)
            if idx is not None:
                self._drag_last = (x, y)

    def on_mouse_drag(self, event):
        x, y = event.x, event.y
        if self.mode.get() == "draw":
            if self._temp_line_id is not None:
                self.canvas.coords(self._temp_line_id, self._start_x, self._start_y, x, y)
        else:
            if self.selected_idx is not None and self._drag_last is not None:
                dx = x - self._drag_last[0]
                dy = y - self._drag_last[1]
                s = self.segments[self.selected_idx]
                s["x1"] += dx
                s["y1"] += dy
                s["x2"] += dx
                s["y2"] += dy
                self.redraw_segment(self.selected_idx)
                self._drag_last = (x, y)

    def on_mouse_up(self, event):
        x, y = event.x, event.y
        if self.mode.get() == "draw":
            if self._temp_line_id is not None:
                self.canvas.delete(self._temp_line_id)
                self._temp_line_id = None

            # avoid tiny segments
            if self._start_x is not None and math.hypot(x - self._start_x, y - self._start_y) >= 5:
                self.add_segment(self._start_x, self._start_y, x, y)

            self._start_x, self._start_y = None, None
        else:
            self._drag_last = None

    # --- Actions ---
    def delete_selected(self):
        if self.selected_idx is None:
            return
        s = self.segments[self.selected_idx]
        self.canvas.delete(s["id"])
        del self.segments[self.selected_idx]
        self.selected_idx = None

    def clear_all(self):
        for s in self.segments:
            self.canvas.delete(s["id"])
        self.segments.clear()
        self.selected_idx = None

    def export_all(self):
        # read settings
        try:
            self.resolution = float(self.res_entry.get().strip())
            self.wall_thickness = int(float(self.th_entry.get().strip()))
            self.wall_height_m = float(self.wh_entry.get().strip())
        except Exception:
            messagebox.showerror("Invalid settings", "Check resolution/thickness/height fields.")
            return

        if self.resolution <= 0:
            messagebox.showerror("Invalid resolution", "Resolution must be > 0.")
            return

        if not self.segments:
            messagebox.showwarning("Nothing to export", "Draw at least one wall segment.")
            return

        out_dir = filedialog.askdirectory(title="Select output folder")
        if not out_dir:
            return

        # collect segments as ints
        segs = []
        for s in self.segments:
            segs.append((int(round(s["x1"])), int(round(s["y1"])),
                         int(round(s["x2"])), int(round(s["y2"]))))

        # occupancy
        # occ = segments_to_occupancy(segs, self.canvas_w, self.canvas_h, self.wall_thickness)
        crop_x, crop_y, crop_w, crop_h = compute_crop_bbox(segs, self.canvas_w, self.canvas_h, margin_px=60)
        # read UI settings
        try:
            target_max_m = float(self.target_entry.get().strip())
            self.wall_thickness = int(float(self.th_entry.get().strip()))
            self.wall_height_m = float(self.wh_entry.get().strip())
        except Exception:
            messagebox.showerror("Invalid settings", "Check target map size / thickness / height.")
            return

        if target_max_m <= 0:
            messagebox.showerror("Invalid target size", "Target map max (m) must be > 0.")
            return

        # auto-scale resolution so cropped map fits in target_max_m meters
        self.resolution = target_max_m / max(crop_w, crop_h)
        self.res_entry.delete(0, tk.END)
        self.res_entry.insert(0, f"{self.resolution:.6f}")
        occ = segments_to_occupancy_cropped(segs, crop_x, crop_y, crop_w, crop_h, self.wall_thickness)

        # write map files
        pgm_path = os.path.join(out_dir, "map.pgm")
        yaml_path = os.path.join(out_dir, "map.yaml")
        world_path = os.path.join(out_dir, "maze_world.sdf")

        write_pgm(pgm_path, occ)

        # YAML origin must shift because you cropped.
        # Keep world centered at (0,0) like before:
        full_origin_x = -(self.canvas_w * self.resolution) / 2.0
        full_origin_y = -(self.canvas_h * self.resolution) / 2.0

        # Crop bottom-left in meters:
        # crop_x shifts +x, crop_y shifts down in image => -y in world, so origin_y increases by crop_y*res? careful:
        # In map.yaml, origin is bottom-left of the IMAGE.
        # When you crop, new image bottom-left corresponds to old image bottom-left shifted by (crop_x, crop_y).
        # In meters, origin_x increases by crop_x*res; origin_y increases by ( (canvas_h - (crop_y+crop_h)) )*res change? That's messy.

        # Easiest consistent method:
        # Define map.yaml origin such that image pixel (0,0) top-left corresponds to world:
        #   x = (px - W/2)*res
        #   y = (H/2 - py)*res
        # For nav2 origin, we need bottom-left (px=0, py=H-1).
        # So:
        #   origin_x = (-W/2)*res
        #   origin_y = (H/2 - (H-1))*res ≈ (-H/2 + 1)*res
        # We'll ignore the +1 pixel detail.

        # For cropped image with dimensions crop_w x crop_h and top-left offset (crop_x, crop_y) in full canvas:
        origin_x = ((crop_x - self.canvas_w/2.0) * self.resolution)
        origin_y = ((self.canvas_h/2.0 - (crop_y + crop_h)) * self.resolution)
        write_yaml(yaml_path, "map.pgm", self.resolution, (origin_x, origin_y))

        
        # world walls
        rects = occupancy_to_rects(occ)
        # write_world_sdf(world_path, rects, self.canvas_w, self.canvas_h, self.resolution, self.wall_height_m)
        write_world_sdf_from_segments(
            world_path,
            segs,
            self.canvas_w, self.canvas_h,
            self.resolution,
            self.wall_thickness,
            self.wall_height_m
        )
        messagebox.showinfo(
            "Export complete",
            f"Saved:\n  {pgm_path}\n  {yaml_path}\n  {world_path}\n\n"
            "Use map.yaml with nav2_map_server.\n"
            "Load maze_world.sdf in Gazebo Harmonic."
        )


def main():
    root = tk.Tk()
    app = MazeEditorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()