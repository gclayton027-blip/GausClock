# Path: /fundamental_fisycs_integrated.py
# Purpose: Field-theoretic synthesis. A2_PhaseClock acts as a signature-blind
#          sampling head that sweeps a heterogeneous population of A3_Particle
#          subscribers. Field cells and architectural subsystems share one
#          ontology: each is a phase-addressed particle whose static-generation
#          signature determines what it does when swept. The clock is the hub;
#          subscribers are the spokes. Mesh-based GPU rendering preserved.
#
#          The same dispatch loop drives:
#            (a) physics reticulation across a wedge of field cells
#            (b) per-Z-layer color texture rebuilds, staggered around the cycle
#            (c) pure architectural diagnostics (no physics meaning)
#          The clock cannot tell them apart and does not need to.

# -----------------------------------------------------------------------------
# 00 - INITIALIZATION & CONFIGURATION LAYER
# -----------------------------------------------------------------------------
import sys
import logging
import numpy as np

from kivy.config import Config
Config.set('graphics', 'position', 'custom')
Config.set('graphics', 'left', '0')
Config.set('graphics', 'top', '0')
Config.set('graphics', 'fullscreen', '0')

from kivy.app import App
from kivy.uix.widget import Widget
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.slider import Slider
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.clock import Clock
from kivy.graphics import Rectangle, Color, Mesh, Line, Ellipse
from kivy.graphics.texture import Texture

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("FisycsEngine")


# =============================================================================
# A1 - FIELD MODEL (physics substrate; every cell is phase-addressed)
# =============================================================================
class A1_FieldModel:
    """
    The deformable clay manifold. 3D grid (gy, gx, gz) of cells, each
    anchored to an origin and characterized by an intrinsic_phase computed
    once from its (x, y) origin position. That phase is the cell's permanent
    address in the rotational scheme. All gz layers at a given (x, y) share
    the same phase — the radar sweeps wedges of the cylinder, not random
    cells. The cell does not know the clock exists; the clock dispatches
    work to cells by address.
    """

    def __init__(self):
        self.MAX_CAPACITY = 100000

        self.active_mask = np.zeros(self.MAX_CAPACITY, dtype=bool)
        self.origins = np.zeros((self.MAX_CAPACITY, 3), dtype=np.float32)
        self.particles = np.zeros((self.MAX_CAPACITY, 3), dtype=np.float32)
        self.base_colors = np.zeros((self.MAX_CAPACITY, 3), dtype=np.float32)
        self.intrinsic_phase = np.zeros(self.MAX_CAPACITY, dtype=np.float32)

        self.gx = 0
        self.gy = 0
        self.gz = 0
        self.grid_shape = (0, 0, 0, 3)

        # Touch / brush knobs
        self.brush_radius = 0.1
        self.brush_strength = 2.0

        # Continuous-physics knobs
        self.cohesion_strength = 0.24
        self.noise_amplitude = 0.0006
        self.curl_strength = 0.0015

        # Reticulation knob (used by FieldReticulationParticle on sweep)
        self.reticulation_strength = 0.45

        self.is_solid_clay = True

        self.checkout_manifold(grid_x=64, grid_y=64, grid_z=5)

    def checkout_manifold(self, grid_x, grid_y, grid_z):
        required = grid_x * grid_y * grid_z
        if required > self.MAX_CAPACITY:
            logger.error(f"requested {required} > capacity {self.MAX_CAPACITY}")
            return

        self.gx, self.gy, self.gz = grid_x, grid_y, grid_z
        self.grid_shape = (grid_y, grid_x, grid_z, 3)

        x, y, z = np.meshgrid(
            np.linspace(0.35, 0.65, grid_x),
            np.linspace(0.35, 0.65, grid_y),
            np.linspace(0.0, 1.0, grid_z),
        )
        temp_origins = np.stack(
            [x.flatten(), y.flatten(), z.flatten()], axis=1
        ).astype(np.float32)

        self.origins[:required] = temp_origins
        self.particles[:required] = temp_origins.copy()

        depth = temp_origins[:, 2]
        self.base_colors[:required, 0] = 0.2 + 0.6 * depth
        self.base_colors[:required, 1] = 0.05 * depth
        self.base_colors[:required, 2] = 0.5 + 0.5 * (1.0 - depth)

        # Permanent phase signature per cell, from origin (x, y) relative to center
        ox = temp_origins[:, 0] - 0.5
        oy = temp_origins[:, 1] - 0.5
        self.intrinsic_phase[:required] = np.arctan2(oy, ox)

        self.active_mask[:] = False
        self.active_mask[:required] = True
        logger.info(f"A1_FieldModel: {required} cells checked out, phase-addressed.")

    # ------------------- input: touch deformation -------------------
    def apply_touch_tensor(self, tx, ty, dx, dy):
        try:
            active = self.active_mask
            p_active = self.particles[active]

            safe_dx = float(np.clip(dx, -0.05, 0.05))
            safe_dy = float(np.clip(dy, -0.05, 0.05))

            dist_sq = (p_active[:, 0] - tx) ** 2 + (p_active[:, 1] - ty) ** 2
            influence = np.exp(-dist_sq / (2.0 * (self.brush_radius ** 2)))
            depth_mult = 0.15 + (0.85 * p_active[:, 2])
            applied = influence * depth_mult * self.brush_strength

            p_active[:, 0] += safe_dx * applied
            p_active[:, 1] += safe_dy * applied
            v_mag = np.sqrt(safe_dx * safe_dx + safe_dy * safe_dy)
            p_active[:, 2] += influence * v_mag * 3.0

            self.particles[active] = p_active
        except Exception as e:
            logger.error(f"apply_touch_tensor: {e}")

    # ------------------- continuous background physics -------------------
    def step_continuous(self, dt):
        """Runs every frame. Laplacian cohesion + background noise + curl + gravity.
        The 'Gaussian' in Gaussian-clock — entropy pumps the field away from rest
        so the sweep always has something to reticulate."""
        try:
            active = self.active_mask
            p_active = self.particles[active]
            o_active = self.origins[active]

            if self.is_solid_clay:
                disp = p_active - o_active
                disp_3d = disp.reshape(self.grid_shape)
                lap = np.zeros_like(disp_3d)
                lap[1:-1, 1:-1] = (
                    disp_3d[2:, 1:-1] + disp_3d[:-2, 1:-1] +
                    disp_3d[1:-1, 2:] + disp_3d[1:-1, :-2] -
                    4 * disp_3d[1:-1, 1:-1]
                )
                safe_k = float(np.clip(self.cohesion_strength, 0.0, 0.24))
                np.clip(lap, -2.0, 2.0, out=lap)
                disp_3d += lap * safe_k
                p_active = o_active + disp_3d.reshape((-1, 3))

            if self.noise_amplitude > 0:
                p_active[:, 0:2] += np.random.normal(
                    0.0, self.noise_amplitude, p_active[:, 0:2].shape
                ).astype(np.float32)

            if self.curl_strength > 0:
                ox = p_active[:, 0] - 0.5
                oy = p_active[:, 1] - 0.5
                p_active[:, 0] += -oy * self.curl_strength
                p_active[:, 1] +=  ox * self.curl_strength

            p_active[:, 2] += (o_active[:, 2] - p_active[:, 2]) * 0.1

            np.nan_to_num(p_active, copy=False, nan=0.5, posinf=5.0, neginf=-5.0)
            np.clip(p_active[:, 0:2], -5.0, 5.0, out=p_active[:, 0:2])
            np.clip(p_active[:, 2:3], -1.0, 10.0, out=p_active[:, 2:3])

            self.particles[active] = p_active
        except Exception as e:
            logger.error(f"step_continuous: {e}")

    # ------------------- phase-gated reticulation -------------------
    def apply_reticulation(self, cell_mask):
        """Called by FieldReticulationParticle when its sweep mask is non-empty.
        Pulls the swept wedge of cells back toward their origins."""
        try:
            active = self.active_mask
            p_active = self.particles[active]
            o_active = self.origins[active]
            if cell_mask.any():
                k = float(np.clip(self.reticulation_strength, 0.0, 0.95))
                p_active[cell_mask] += (
                    o_active[cell_mask] - p_active[cell_mask]
                ) * k
                self.particles[active] = p_active
        except Exception as e:
            logger.error(f"apply_reticulation: {e}")


# =============================================================================
# A2 - PHASE CLOCK (signature-blind sampling head; the hub)
# =============================================================================
class A2_PhaseClock:
    """
    The conductor. Maintains a rotating angular position (the 'hand') and
    sweeps over a population of A3_Particle subscribers. Knows nothing about
    what its subscribers do — only their phase address and how to ask each
    one 'are you in beam?'. When a subscriber says yes, the clock invokes
    its on_sweep callback. That callback might update field cells, rebuild
    a texture, fire a sound, push to a backend — the clock is blind to all
    of it.

    Exception isolation: a faulty subscriber is logged and skipped without
    affecting the rest of the bus. Fault isolation by phase-spaced execution
    rather than by spatial walls.

    Public surface:
        subscribe(particle)         register a subscriber
        tick(dt)                    advance the hand and dispatch sweeps
        current_angle               read the current hand position
        angular_distance(target)    useful for external queries
    """

    def __init__(self):
        self.subscribers = []
        self._angle = 0.0
        self.rate = 2.0
        self.tick_count = 0
        self.revolution_count = 0

    def subscribe(self, particle):
        self.subscribers.append(particle)
        logger.info(f"A2_PhaseClock: subscribed {particle.name} @ phase={particle.phase}")

    @property
    def current_angle(self):
        """Hand position in [-pi, pi]."""
        return self._angle - np.pi

    def angular_distance(self, target_phase):
        a = self.current_angle
        return float(np.abs(np.arctan2(
            np.sin(target_phase - a), np.cos(target_phase - a),
        )))

    def tick(self, dt):
        prev = self._angle
        self._angle = (self._angle + dt * self.rate) % (2 * np.pi)
        if self._angle < prev:
            self.revolution_count += 1
        self.tick_count += 1

        hand = self.current_angle
        for p in self.subscribers:
            try:
                mask = p.is_in_beam(hand)
                if isinstance(mask, np.ndarray):
                    if mask.any():
                        p.on_sweep(hand, mask)
                else:
                    if bool(mask):
                        p.on_sweep(hand, True)
            except Exception as e:
                logger.error(f"A2_PhaseClock: subscriber {p.name} faulted: {e}")


# =============================================================================
# A3 - PARTICLE (unified ontology for everything the clock sweeps)
# =============================================================================
class A3_Particle:
    """
    Base class. Anything that wants the clock to sweep it implements:
        is_in_beam(hand_angle) -> bool or numpy_mask
        on_sweep(hand_angle, mask) -> None

    A particle is fully characterized by:
        - its phase signature (its address in the sweep)
        - its beam width (the angular sector that activates it)
        - its work function (what happens when swept)

    Field cells and architectural subsystems share this type. The clock
    cannot distinguish them and does not need to.
    """

    def __init__(self, phase=0.0, beam_width=0.5, name="anonymous"):
        self.phase = phase
        self.beam_width = beam_width
        self.name = name

    def is_in_beam(self, hand_angle):
        d = abs(np.arctan2(
            np.sin(self.phase - hand_angle),
            np.cos(self.phase - hand_angle),
        ))
        return d < self.beam_width

    def on_sweep(self, hand_angle, mask):
        pass  # override


class FieldReticulationParticle(A3_Particle):
    """
    The original radar mechanism, refactored as a Particle subscriber.
    is_in_beam returns a per-cell mask over the field — the cells whose
    intrinsic_phase is currently under the sweep get pulled home. One
    Particle addressing N subordinate phase-addressed entities.
    """

    def __init__(self, model, beam_width=0.5):
        super().__init__(phase=None, beam_width=beam_width, name="field_reticulation")
        self.model = model

    def is_in_beam(self, hand_angle):
        active = self.model.active_mask
        phases = self.model.intrinsic_phase[active]
        diff = np.abs(np.arctan2(
            np.sin(phases - hand_angle),
            np.cos(phases - hand_angle),
        ))
        return diff < self.beam_width

    def on_sweep(self, hand_angle, mask):
        self.model.apply_reticulation(mask)


class LayerTextureParticle(A3_Particle):
    """
    One per Z-layer. Each layer occupies its own phase sector of the
    rotation, distributed evenly. Texture rebuilds are edge-triggered:
    fire once on beam entry, not every tick the beam is overhead.

    Demonstrates the throughput/responsiveness trade-off literally —
    at clock_rate=2 rad/s and gz=5, each layer rebuilds its texture
    roughly every (2*pi / clock_rate) seconds. Slow clock = visible
    'wave' of brightness propagating around the cylinder as each
    layer's lighting updates in turn. Fast clock = near-realtime.
    The user adjusts via the UI slider; the trade-off is parametric.
    """

    def __init__(self, renderer, layer_index, total_layers):
        phase = -np.pi + (2 * np.pi * layer_index / total_layers)
        beam_width = (np.pi / total_layers) * 1.1   # ~10% overlap for safety
        super().__init__(
            phase=phase, beam_width=beam_width,
            name=f"layer_texture_{layer_index}",
        )
        self.renderer = renderer
        self.layer_index = layer_index
        self.was_in_beam = False
        self.refresh_count = 0

    def is_in_beam(self, hand_angle):
        in_beam = super().is_in_beam(hand_angle)
        if not in_beam:
            self.was_in_beam = False
        return in_beam

    def on_sweep(self, hand_angle, mask):
        if not self.was_in_beam:
            self.renderer.refresh_layer_texture(self.layer_index)
            self.refresh_count += 1
            self.was_in_beam = True


class DiagnosticParticle(A3_Particle):
    """
    Architectural particle: logs the first time the sweep crosses its
    quadrant address, then stays quiet. Proves the bus dispatches to
    entities with zero physics relationship to the field. Same type,
    same dispatch path, completely unrelated work.
    """

    def __init__(self, phase, quadrant_name):
        super().__init__(
            phase=phase, beam_width=0.05,
            name=f"diag_{quadrant_name}",
        )
        self.quadrant_name = quadrant_name
        self.fired = False

    def on_sweep(self, hand_angle, mask):
        if not self.fired:
            logger.info(
                f"  [diagnostic] hand crossed quadrant '{self.quadrant_name}' "
                f"at angle={hand_angle:+.3f}"
            )
            self.fired = True


# =============================================================================
# B1 - HYBRID RENDERER (mesh + splat; texture refresh exposed for the clock)
# =============================================================================
class B1_HybridRenderer(Widget):
    """
    Same dual-pipeline mesh renderer as before, restructured so texture
    rebuilds are no longer driven by the renderer itself — they're called
    by LayerTextureParticle subscribers when their sector is swept.

    Every frame, render_geometry() updates vertex positions (cheap, GPU-
    interpolated). Color texture rebuilds happen on the clock's schedule.
    """

    def __init__(self, model, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        gx, gy, gz = model.gx, model.gy, model.gz

        self.indices = self._build_triangle_indices(gx, gy)

        u_lin = np.linspace(0.0, 1.0, gx, dtype=np.float32)
        v_lin = np.linspace(0.0, 1.0, gy, dtype=np.float32)
        uu, vv = np.meshgrid(u_lin, v_lin)
        self._uv_u = uu
        self._uv_v = vv
        self._verts = np.empty((gy, gx, 4), dtype=np.float32)
        self._verts[:, :, 2] = uu
        self._verts[:, :, 3] = vv

        self.splat_texture = Texture.create(size=(256, 256), colorfmt='rgb')
        self.splat_texture.mag_filter = 'nearest'

        with self.canvas:
            Color(0.05, 0.0, 0.1, 1.0)
            self.bg_rect = Rectangle(size=self.size, pos=self.pos)

            self._mesh_color = Color(1.0, 1.0, 1.0, 1.0)
            self.meshes = []
            self.layer_textures = []
            zero_verts = [0.0] * (gx * gy * 4)
            for _ in range(gz):
                tex = Texture.create(size=(gx, gy), colorfmt='rgb')
                tex.mag_filter = 'linear'
                tex.min_filter = 'linear'
                self.layer_textures.append(tex)
                mesh = Mesh(
                    vertices=zero_verts, indices=self.indices,
                    mode='triangles', texture=tex,
                )
                self.meshes.append(mesh)

            self._splat_color = Color(1.0, 1.0, 1.0, 0.0)
            self.splat_rect = Rectangle(
                size=self.size, pos=self.pos, texture=self.splat_texture
            )

        self.bind(size=self._update_geom, pos=self._update_geom)
        # Initial texture fill so layers aren't black before first sweep
        for k in range(gz):
            self.refresh_layer_texture(k)

    def _update_geom(self, *_a):
        self.bg_rect.size = self.size
        self.bg_rect.pos = self.pos
        self.splat_rect.size = self.size
        self.splat_rect.pos = self.pos

    @staticmethod
    def _build_triangle_indices(gx, gy):
        n_quads = (gx - 1) * (gy - 1)
        idx = np.empty(n_quads * 6, dtype=np.int32)
        k = 0
        for j in range(gy - 1):
            row = j * gx
            nrow = (j + 1) * gx
            for i in range(gx - 1):
                v00, v10 = row + i, row + i + 1
                v01, v11 = nrow + i, nrow + i + 1
                idx[k]     = v00; idx[k + 1] = v10; idx[k + 2] = v11
                idx[k + 3] = v00; idx[k + 4] = v11; idx[k + 5] = v01
                k += 6
        return idx.tolist()

    def on_touch_move(self, touch):
        if not self.collide_point(*touch.pos):
            return False
        w = max(self.width, 1.0)
        h = max(self.height, 1.0)
        self.model.apply_touch_tensor(
            (touch.x - self.x) / w,
            (touch.y - self.y) / h,
            touch.dx / w,
            touch.dy / h,
        )
        return True

    # ------- every frame: vertex positions update; cheap GPU upload -------
    def render_geometry(self):
        try:
            if self.model.is_solid_clay:
                self._mesh_color.a = 1.0
                self._splat_color.a = 0.0
                self._update_mesh_vertices()
            else:
                self._mesh_color.a = 0.0
                self._splat_color.a = 1.0
                self._render_splat()
        except Exception as e:
            logger.critical(f"render_geometry: {e}")

    def _update_mesh_vertices(self):
        m = self.model
        gx, gy, gz = m.gx, m.gy, m.gz
        N = gx * gy * gz
        particles_grid = m.particles[:N].reshape(gy, gx, gz, 3)
        w, h = float(self.width), float(self.height)
        x0, y0 = float(self.x), float(self.y)
        verts = self._verts

        for k in range(gz):
            p_layer = particles_grid[:, :, k, :]
            iso_x = p_layer[:, :, 0] + p_layer[:, :, 2] * 0.05
            iso_y = p_layer[:, :, 1] + p_layer[:, :, 2] * 0.07
            verts[:, :, 0] = x0 + iso_x * w
            verts[:, :, 1] = y0 + iso_y * h
            self.meshes[k].vertices = verts.reshape(-1).tolist()

    # ------- on demand from LayerTextureParticle: rebuild one texture -------
    def refresh_layer_texture(self, k):
        try:
            m = self.model
            gx, gy, gz = m.gx, m.gy, m.gz
            N = gx * gy * gz
            particles_grid = m.particles[:N].reshape(gy, gx, gz, 3)
            origins_grid = m.origins[:N].reshape(gy, gx, gz, 3)
            base_grid = m.base_colors[:N].reshape(gy, gx, gz, 3)

            p_layer = particles_grid[:, :, k, :]
            o_layer = origins_grid[:, :, k, :]
            c_layer = base_grid[:, :, k, :]

            z_stretch = np.maximum(0.0, p_layer[:, :, 2] - o_layer[:, :, 2])
            brightness = z_stretch[:, :, None] * 1.5
            rgb = np.clip(c_layer + brightness, 0.0, 1.0)
            self.layer_textures[k].blit_buffer(
                (rgb * 255).astype(np.uint8).tobytes(),
                colorfmt='rgb', bufferfmt='ubyte',
            )
        except Exception as e:
            logger.error(f"refresh_layer_texture[{k}]: {e}")

    def _render_splat(self):
        m = self.model
        active = m.active_mask
        p_active = m.particles[active]
        c_active = m.base_colors[active]
        o_active = m.origins[active]

        z_order = np.argsort(p_active[:, 2])
        p_sorted = p_active[z_order]
        c_sorted = c_active[z_order]
        o_sorted = o_active[z_order]

        iso_x = p_sorted[:, 0] + p_sorted[:, 2] * 0.05
        iso_y = p_sorted[:, 1] + p_sorted[:, 2] * 0.07
        safe_x = np.clip(iso_x, -2.0, 2.0)
        safe_y = np.clip(iso_y, -2.0, 2.0)
        px = (safe_x * 255).astype(np.int32)
        py = (safe_y * 255).astype(np.int32)

        z_stretch = np.maximum(0.0, p_sorted[:, 2] - o_sorted[:, 2])
        brightness = z_stretch[:, None] * 1.5
        colors = np.clip(c_sorted + brightness, 0.0, 1.0)

        img = np.zeros((256, 256, 3), dtype=np.float32)
        valid = (px >= 0) & (px < 256) & (py >= 0) & (py < 256)
        img[py[valid], px[valid]] = colors[valid]
        self.splat_texture.blit_buffer(
            (img * 255).astype(np.uint8).tobytes(),
            colorfmt='rgb', bufferfmt='ubyte',
        )
        self.splat_rect.texture = self.splat_texture


# =============================================================================
# B2 - UI LAYER
# =============================================================================
class B2_SpineOfNightUI(BoxLayout):
    def __init__(self, model, phase_clock, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.phase_clock = phase_clock
        self.orientation = 'vertical'
        self.padding = [40, 20, 40, 40]
        self.spacing = 4

        self.add_widget(Label(
            text="[color=a832a8]Deformation Radius (Brush)[/color]",
            markup=True, size_hint_y=0.18))
        s = Slider(min=0.01, max=0.3, value=model.brush_radius, size_hint_y=0.35)
        s.bind(value=lambda _i, v: setattr(model, 'brush_radius', float(v)))
        self.add_widget(s)

        self.add_widget(Label(
            text="[color=32a852]Cohesion  (Von Neumann \u2264 0.24)[/color]",
            markup=True, size_hint_y=0.18))
        s = Slider(min=0.0, max=0.24, value=model.cohesion_strength, size_hint_y=0.35)
        s.bind(value=lambda _i, v: setattr(model, 'cohesion_strength', float(v)))
        self.add_widget(s)

        self.add_widget(Label(
            text="[color=325aa8]Phase Clock Rate (rad/s)[/color]",
            markup=True, size_hint_y=0.18))
        s = Slider(min=0.2, max=8.0, value=phase_clock.rate, size_hint_y=0.35)
        s.bind(value=lambda _i, v: setattr(phase_clock, 'rate', float(v)))
        self.add_widget(s)

        self.add_widget(Label(
            text="[color=eb7434]Reticulation Strength[/color]",
            markup=True, size_hint_y=0.18))
        s = Slider(min=0.0, max=0.95, value=model.reticulation_strength, size_hint_y=0.35)
        s.bind(value=lambda _i, v: setattr(model, 'reticulation_strength', float(v)))
        self.add_widget(s)

        self.phase_label = Label(
            text="phase: 0.00", markup=True, size_hint_y=0.3,
        )
        self.add_widget(self.phase_label)

        self.btn_mode = Button(
            text="[b]MODE: SOLID CLAY (MESH)[/b]",
            markup=True, background_color=(0.8, 0.4, 0.1, 1),
            size_hint_y=0.45)
        self.btn_mode.bind(on_press=self._toggle_mode)
        self.add_widget(self.btn_mode)

    def _toggle_mode(self, instance):
        self.model.is_solid_clay = not self.model.is_solid_clay
        if self.model.is_solid_clay:
            instance.text = "[b]MODE: SOLID CLAY (MESH)[/b]"
            instance.background_color = (0.8, 0.4, 0.1, 1)
        else:
            instance.text = "[b]MODE: LIQUID PAINT (SPLAT)[/b]"
            instance.background_color = (0.1, 0.8, 0.4, 1)

    def refresh_readouts(self):
        a = self.phase_clock.current_angle
        self.phase_label.text = (
            f"[b]phase:[/b] {a:+.3f}   "
            f"[b]rev:[/b] {self.phase_clock.revolution_count}   "
            f"[b]subs:[/b] {len(self.phase_clock.subscribers)}"
        )


# =============================================================================
# B3 - PHASE INDICATOR (visualizes the sweep hand as a small clock face)
# =============================================================================
class B3_PhaseIndicator(Widget):
    """A pure-visualization spoke. Reads the clock by reference, draws a
    rotating hand on a small clock face. Demonstrates that an unrelated
    subsystem can subscribe to the clock state without going through the
    sweep dispatcher at all — it just samples current_angle each frame."""

    def __init__(self, clock, **kwargs):
        super().__init__(**kwargs)
        self.phase_clock = clock
        with self.canvas:
            Color(0.10, 0.05, 0.20, 0.55)
            self.face_bg = Ellipse(pos=(0, 0), size=(10, 10))
            Color(0.55, 0.45, 0.75, 0.9)
            self.face_ring = Line(circle=(5, 5, 5), width=1.0)
            Color(1.0, 0.9, 0.3, 0.9)
            self.hand = Line(points=[0, 0, 0, 0], width=1.5)
            Color(1.0, 0.9, 0.3, 1.0)
            self.hub = Ellipse(pos=(0, 0), size=(4, 4))

    def refresh(self):
        cx = self.x + self.width / 2
        cy = self.y + self.height / 2
        r = min(self.width, self.height) * 0.4
        self.face_bg.pos = (cx - r, cy - r)
        self.face_bg.size = (2 * r, 2 * r)
        self.face_ring.circle = (cx, cy, r)
        a = self.phase_clock.current_angle
        ex = cx + r * np.cos(a)
        ey = cy + r * np.sin(a)
        self.hand.points = [cx, cy, ex, ey]
        self.hub.pos = (cx - 2, cy - 2)


# =============================================================================
# C1 - CONTROLLER (wires the hub and its spokes)
# =============================================================================
class C1_FundamentalFisycsApp(App):
    def build(self):
        try:
            self.root = FloatLayout()

            # ---- Model ----
            self.model = A1_FieldModel()

            # ---- Hub ----
            self.phase_clock = A2_PhaseClock()

            # ---- Views ----
            self.renderer = B1_HybridRenderer(model=self.model, size_hint=(1, 1))
            self.indicator = B3_PhaseIndicator(
                clock=self.phase_clock,
                size_hint=(0.13, 0.06),
                pos_hint={'right': 0.98, 'top': 0.99},
            )
            self.ui = B2_SpineOfNightUI(
                model=self.model,
                phase_clock=self.phase_clock,
                size_hint=(1, 0.45),
                pos_hint={'y': 0.0},
            )
            self.root.add_widget(self.renderer)
            self.root.add_widget(self.indicator)
            self.root.add_widget(self.ui)

            # ---- Spokes: heterogeneous subscribers, one ontology ----
            # (a) Physics — one Particle that addresses gx*gy*gz field cells
            self.phase_clock.subscribe(
                FieldReticulationParticle(self.model, beam_width=0.55)
            )

            # (b) Render — one Particle per Z-layer, evenly distributed
            for k in range(self.model.gz):
                self.phase_clock.subscribe(
                    LayerTextureParticle(self.renderer, k, self.model.gz)
                )

            # (c) Architectural — pure logging spokes on the same bus
            for name, phase in [
                ("east",  0.0),
                ("north", np.pi / 2),
                ("west",  np.pi - 0.01),
                ("south", -np.pi / 2),
            ]:
                self.phase_clock.subscribe(DiagnosticParticle(phase, name))

            logger.info(
                f"C1: phase clock wired with {len(self.phase_clock.subscribers)} "
                f"heterogeneous subscribers (1 physics, "
                f"{self.model.gz} render, 4 diagnostic)."
            )

            Clock.schedule_interval(self._tick, 1.0 / 60.0)
            return self.root
        except Exception as e:
            logger.critical(f"C1 build failed: {e}")
            raise

    def _tick(self, dt):
        # 1. Background continuous physics
        self.model.step_continuous(dt)
        # 2. Hub advances; all subscribers dispatched if in beam
        self.phase_clock.tick(dt)
        # 3. Renderer pushes vertex positions (textures already current)
        self.renderer.render_geometry()
        # 4. Pure-visualization spoke samples clock state
        self.indicator.refresh()
        # 5. UI readouts
        self.ui.refresh_readouts()


if __name__ == "__main__":
    C1_FundamentalFisycsApp().run()
