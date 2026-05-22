# Path: /fundamental_fisycs_integrated.py
# Purpose: Multi-clock domain crossing. Each Z-layer owns a dedicated
#          A2_PhaseClock running at its own intrinsic rate ratio. A single
#          master-speed slider scales all clocks uniformly so their relative
#          rhythms stay locked while the absolute pace is user-tunable.
#
#          The cylinder shows N independent reticulation sweeps propagating
#          at N different speeds. The indicator overlay shows one clock face
#          with N colored hands, each at its layer's current angle. The
#          architectural thesis — clock domain crossing as the substrate —
#          is now literal: every layer is its own temporal world, coordinated
#          but not synchronized.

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
# A1 - FIELD MODEL (physics substrate; per-layer reticulation API)
# =============================================================================
class A1_FieldModel:
    """
    3D clay manifold. intrinsic_phase per cell is derived from origin (x, y)
    only — every z-layer at the same (x, y) shares the same phase. Each
    layer's clock sweeps the same phase distribution at its own rate.

    New API exposed to per-layer subscribers:
        is_layer_in_beam(k, hand_angle, beam_width) -> (gy, gx) bool mask
        apply_layer_reticulation(k, mask2d)         -> mutates layer-k cells
    """

    def __init__(self):
        self.MAX_CAPACITY = 100000
        self.active_mask = np.zeros(self.MAX_CAPACITY, dtype=bool)
        self.origins = np.zeros((self.MAX_CAPACITY, 3), dtype=np.float32)
        self.particles = np.zeros((self.MAX_CAPACITY, 3), dtype=np.float32)
        self.base_colors = np.zeros((self.MAX_CAPACITY, 3), dtype=np.float32)
        self.intrinsic_phase = np.zeros(self.MAX_CAPACITY, dtype=np.float32)

        self.gx = self.gy = self.gz = 0
        self.grid_shape = (0, 0, 0, 3)

        # Tunables
        self.brush_radius = 0.1
        self.brush_strength = 2.0
        self.cohesion_strength = 0.24
        self.noise_amplitude = 0.0006
        self.curl_strength = 0.0015
        self.reticulation_strength = 0.45

        self.is_solid_clay = True
        self.checkout_manifold(64, 64, 5)

    def checkout_manifold(self, gx, gy, gz):
        required = gx * gy * gz
        if required > self.MAX_CAPACITY:
            logger.error(f"requested {required} > capacity {self.MAX_CAPACITY}")
            return

        self.gx, self.gy, self.gz = gx, gy, gz
        self.grid_shape = (gy, gx, gz, 3)

        x, y, z = np.meshgrid(
            np.linspace(0.35, 0.65, gx),
            np.linspace(0.35, 0.65, gy),
            np.linspace(0.0, 1.0, gz),
        )
        origins = np.stack(
            [x.flatten(), y.flatten(), z.flatten()], axis=1
        ).astype(np.float32)

        self.origins[:required] = origins
        self.particles[:required] = origins.copy()

        d = origins[:, 2]
        self.base_colors[:required, 0] = 0.2 + 0.6 * d
        self.base_colors[:required, 1] = 0.05 * d
        self.base_colors[:required, 2] = 0.5 + 0.5 * (1.0 - d)

        ox = origins[:, 0] - 0.5
        oy = origins[:, 1] - 0.5
        self.intrinsic_phase[:required] = np.arctan2(oy, ox)

        self.active_mask[:] = False
        self.active_mask[:required] = True
        logger.info(f"A1_FieldModel: {required} cells, phase-addressed.")

    # ------------------- input: touch deformation -------------------
    def apply_touch_tensor(self, tx, ty, dx, dy):
        try:
            active = self.active_mask
            p = self.particles[active]
            sdx = float(np.clip(dx, -0.05, 0.05))
            sdy = float(np.clip(dy, -0.05, 0.05))

            d2 = (p[:, 0] - tx) ** 2 + (p[:, 1] - ty) ** 2
            inf = np.exp(-d2 / (2.0 * (self.brush_radius ** 2)))
            dm = 0.15 + 0.85 * p[:, 2]
            app = inf * dm * self.brush_strength

            p[:, 0] += sdx * app
            p[:, 1] += sdy * app
            vm = np.sqrt(sdx * sdx + sdy * sdy)
            p[:, 2] += inf * vm * 3.0

            self.particles[active] = p
        except Exception as e:
            logger.error(f"apply_touch_tensor: {e}")

    # ------------------- continuous background physics -------------------
    def step_continuous(self, dt):
        try:
            active = self.active_mask
            p = self.particles[active]
            o = self.origins[active]

            if self.is_solid_clay:
                disp = p - o
                d3 = disp.reshape(self.grid_shape)
                lap = np.zeros_like(d3)
                lap[1:-1, 1:-1] = (
                    d3[2:, 1:-1] + d3[:-2, 1:-1] +
                    d3[1:-1, 2:] + d3[1:-1, :-2] -
                    4 * d3[1:-1, 1:-1]
                )
                k = float(np.clip(self.cohesion_strength, 0.0, 0.24))
                np.clip(lap, -2.0, 2.0, out=lap)
                d3 += lap * k
                p = o + d3.reshape((-1, 3))

            if self.noise_amplitude > 0:
                p[:, 0:2] += np.random.normal(
                    0.0, self.noise_amplitude, p[:, 0:2].shape
                ).astype(np.float32)

            if self.curl_strength > 0:
                ox = p[:, 0] - 0.5
                oy = p[:, 1] - 0.5
                p[:, 0] += -oy * self.curl_strength
                p[:, 1] +=  ox * self.curl_strength

            p[:, 2] += (o[:, 2] - p[:, 2]) * 0.1

            np.nan_to_num(p, copy=False, nan=0.5, posinf=5.0, neginf=-5.0)
            np.clip(p[:, 0:2], -5.0, 5.0, out=p[:, 0:2])
            np.clip(p[:, 2:3], -1.0, 10.0, out=p[:, 2:3])

            self.particles[active] = p
        except Exception as e:
            logger.error(f"step_continuous: {e}")

    # ------------------- per-layer phase-gated query/mutation -------------------
    def is_layer_in_beam(self, k, hand_angle, beam_width):
        """Return (gy, gx) bool mask of layer-k cells whose phase is under sweep."""
        N = self.gx * self.gy * self.gz
        phases = self.intrinsic_phase[:N].reshape(self.gy, self.gx, self.gz)
        phases_k = phases[:, :, k]
        diff = np.abs(np.arctan2(
            np.sin(phases_k - hand_angle),
            np.cos(phases_k - hand_angle),
        ))
        return diff < beam_width

    def apply_layer_reticulation(self, k, mask2d):
        """Pull masked layer-k cells back toward origins. Mask is (gy, gx)."""
        try:
            if not mask2d.any():
                return
            N = self.gx * self.gy * self.gz
            particles_3d = self.particles[:N].reshape(self.gy, self.gx, self.gz, 3)
            origins_3d = self.origins[:N].reshape(self.gy, self.gx, self.gz, 3)
            layer_p = particles_3d[:, :, k, :]   # view, (gy, gx, 3)
            layer_o = origins_3d[:, :, k, :]
            s = float(np.clip(self.reticulation_strength, 0.0, 0.95))
            # Fancy-indexed in-place write goes through the view to self.particles
            layer_p[mask2d] += (layer_o[mask2d] - layer_p[mask2d]) * s
        except Exception as e:
            logger.error(f"apply_layer_reticulation[{k}]: {e}")


# =============================================================================
# A2 - PHASE CLOCK (one hub per layer; rate_ratio is intrinsic personality)
# =============================================================================
class A2_PhaseClock:
    """
    A single hub. rate_ratio is the clock's intrinsic 'personality' — its
    speed relative to a master scaler set externally each tick. Knows nothing
    about what its subscribers do; just sweeps and dispatches by phase.

    Multiple clocks running side by side, each with its own subscribers and
    its own rate, is the literal expression of clock domain crossing: every
    domain runs at its own pace, coordinated by being on the same dispatch
    grid but not synchronized.
    """

    def __init__(self, name="clock", rate_ratio=1.0):
        self.name = name
        self.rate_ratio = float(rate_ratio)
        self.rate = 1.0  # effective rate; set by orchestrator each tick
        self.subscribers = []
        self._angle = 0.0
        self.tick_count = 0
        self.revolution_count = 0

    def subscribe(self, particle):
        self.subscribers.append(particle)
        logger.info(f"A2_PhaseClock[{self.name}]: subscribed {particle.name}")

    @property
    def current_angle(self):
        """Hand position in [-pi, pi]."""
        return self._angle - np.pi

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
                logger.error(f"clock[{self.name}]: subscriber {p.name} faulted: {e}")


# =============================================================================
# A3 - PARTICLE ONTOLOGY
# =============================================================================
class A3_Particle:
    """Base. Every subscriber is one of these — physics, render, or other."""

    def __init__(self, phase=0.0, beam_width=0.5, name="anonymous"):
        self.phase = phase
        self.beam_width = beam_width
        self.name = name

    def is_in_beam(self, hand_angle):
        return False

    def on_sweep(self, hand_angle, mask):
        pass


class LayerReticulationParticle(A3_Particle):
    """
    Per-layer radar. is_in_beam returns a (gy, gx) mask of layer-k cells
    whose intrinsic_phase is currently under the layer's clock sweep.
    on_sweep pulls those cells home. One Particle addressing gy*gx
    subordinate phase-addressed entities, all within a single layer.
    """

    def __init__(self, model, layer_index, beam_width=0.55):
        super().__init__(phase=None, beam_width=beam_width,
                         name=f"reticulate_L{layer_index}")
        self.model = model
        self.layer_index = layer_index

    def is_in_beam(self, hand_angle):
        return self.model.is_layer_in_beam(
            self.layer_index, hand_angle, self.beam_width,
        )

    def on_sweep(self, hand_angle, mask):
        self.model.apply_layer_reticulation(self.layer_index, mask)


class LayerTextureParticle(A3_Particle):
    """
    Edge-triggered texture rebuild for layer k. With each layer on its
    own clock at its own rate, refreshes naturally desynchronize — the
    staggering is provided by rate differences, not by spatial phase
    offsets. All layers fire at phase=0 of their respective clocks;
    each clock arrives there at its own pace.
    """

    def __init__(self, renderer, layer_index, phase=0.0, beam_width=0.4):
        super().__init__(phase=phase, beam_width=beam_width,
                         name=f"texture_L{layer_index}")
        self.renderer = renderer
        self.layer_index = layer_index
        self.was_in_beam = False
        self.refresh_count = 0

    def is_in_beam(self, hand_angle):
        d = abs(np.arctan2(
            np.sin(self.phase - hand_angle),
            np.cos(self.phase - hand_angle),
        ))
        in_b = d < self.beam_width
        if not in_b:
            self.was_in_beam = False
        return in_b

    def on_sweep(self, hand_angle, mask):
        if not self.was_in_beam:
            self.renderer.refresh_layer_texture(self.layer_index)
            self.refresh_count += 1
            self.was_in_beam = True


# =============================================================================
# B1 - HYBRID RENDERER (mesh + splat; unchanged from prior iteration)
# =============================================================================
class B1_HybridRenderer(Widget):

    def __init__(self, model, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        gx, gy, gz = model.gx, model.gy, model.gz

        self.indices = self._build_triangle_indices(gx, gy)

        u_lin = np.linspace(0.0, 1.0, gx, dtype=np.float32)
        v_lin = np.linspace(0.0, 1.0, gy, dtype=np.float32)
        uu, vv = np.meshgrid(u_lin, v_lin)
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
                self.meshes.append(Mesh(
                    vertices=zero_verts, indices=self.indices,
                    mode='triangles', texture=tex,
                ))

            self._splat_color = Color(1.0, 1.0, 1.0, 0.0)
            self.splat_rect = Rectangle(
                size=self.size, pos=self.pos, texture=self.splat_texture
            )

        self.bind(size=self._update_geom, pos=self._update_geom)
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
        px = (np.clip(iso_x, -2.0, 2.0) * 255).astype(np.int32)
        py = (np.clip(iso_y, -2.0, 2.0) * 255).astype(np.int32)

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
# B2 - COMPACT UI (horizontal label+slider rows; 4 knobs total)
# =============================================================================
class _CompactRow(BoxLayout):
    """Label on left, slider on right, single row. Keeps the UI dense."""
    def __init__(self, label_text, color_hex, mn, mx, val, on_change, **kwargs):
        super().__init__(orientation='horizontal', size_hint_y=0.2, **kwargs)
        lbl = Label(
            text=f"[color={color_hex}][b]{label_text}[/b][/color]",
            markup=True, size_hint_x=0.35, font_size='13sp',
            halign='right', valign='middle',
        )
        lbl.bind(size=lambda i, _v: setattr(i, 'text_size', (i.width - 8, i.height)))
        s = Slider(min=mn, max=mx, value=val, size_hint_x=0.65)
        s.bind(value=lambda _i, v: on_change(float(v)))
        self.add_widget(lbl)
        self.add_widget(s)


class B2_SpineOfNightUI(BoxLayout):
    def __init__(self, model, get_master_rate, set_master_rate, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.orientation = 'vertical'
        self.padding = [20, 8, 20, 25]
        self.spacing = 2

        self.add_widget(_CompactRow(
            "Brush", "a832a8", 0.01, 0.3, model.brush_radius,
            lambda v: setattr(model, 'brush_radius', v),
        ))
        self.add_widget(_CompactRow(
            "Cohesion", "32a852", 0.0, 0.24, model.cohesion_strength,
            lambda v: setattr(model, 'cohesion_strength', v),
        ))
        self.add_widget(_CompactRow(
            "Master Speed", "ffd24a", 0.1, 4.0, get_master_rate(),
            set_master_rate,
        ))
        self.add_widget(_CompactRow(
            "Reticulation", "eb7434", 0.0, 0.95, model.reticulation_strength,
            lambda v: setattr(model, 'reticulation_strength', v),
        ))

        self.phase_label = Label(
            text="", markup=True, size_hint_y=0.18, font_size='11sp',
        )
        self.add_widget(self.phase_label)

        self.btn_mode = Button(
            text="[b]SOLID CLAY (MESH)[/b]", markup=True,
            background_color=(0.8, 0.4, 0.1, 1), size_hint_y=0.3,
        )
        self.btn_mode.bind(on_press=self._toggle_mode)
        self.add_widget(self.btn_mode)

    def _toggle_mode(self, instance):
        self.model.is_solid_clay = not self.model.is_solid_clay
        if self.model.is_solid_clay:
            instance.text = "[b]SOLID CLAY (MESH)[/b]"
            instance.background_color = (0.8, 0.4, 0.1, 1)
        else:
            instance.text = "[b]LIQUID PAINT (SPLAT)[/b]"
            instance.background_color = (0.1, 0.8, 0.4, 1)

    def refresh_readouts(self, clocks):
        rates = " · ".join(f"{c.rate:.2f}" for c in clocks)
        rev0 = clocks[0].revolution_count if clocks else 0
        revN = clocks[-1].revolution_count if clocks else 0
        self.phase_label.text = (
            f"[b]rad/s:[/b] {rates}    "
            f"[b]rev L0/L{len(clocks)-1}:[/b] {rev0}/{revN}"
        )


# =============================================================================
# B3 - MULTI-PHASE INDICATOR (one face, N colored hands)
# =============================================================================
class B3_MultiPhaseIndicator(Widget):
    """
    Visualizes all clocks on one face. Each hand is colored to match its
    layer's depth — deep blue at the back, warm pink at the front. The
    hands rotate at different rates because each clock has its own rate
    ratio; you see clock domain crossing as a constantly evolving pattern.
    """

    def __init__(self, clocks, hand_colors, **kwargs):
        super().__init__(**kwargs)
        self.phase_clocks = clocks

        with self.canvas:
            # Face background
            Color(0.10, 0.05, 0.20, 0.65)
            self.face_bg = Ellipse(pos=(0, 0), size=(10, 10))
            # Face ring
            Color(0.55, 0.45, 0.75, 0.85)
            self.face_ring = Line(circle=(5, 5, 5), width=1.0)
            # Small tick mark at "east" (phase 0) for orientation
            Color(0.7, 0.6, 0.85, 0.7)
            self.tick_east = Line(points=[0, 0, 0, 0], width=1.0)

            # Hands: one Color + Line per clock, in subscription order
            self._hand_lines = []
            for col in hand_colors:
                Color(*col)
                ln = Line(points=[0, 0, 0, 0], width=1.6)
                self._hand_lines.append(ln)

            # Central hub
            Color(0.95, 0.85, 0.3, 1.0)
            self.hub = Ellipse(pos=(0, 0), size=(4, 4))

    def refresh(self):
        cx = self.x + self.width / 2.0
        cy = self.y + self.height / 2.0
        r = min(self.width, self.height) * 0.42

        self.face_bg.pos = (cx - r, cy - r)
        self.face_bg.size = (2 * r, 2 * r)
        self.face_ring.circle = (cx, cy, r)
        # Tick at phase 0 = east (positive x axis)
        self.tick_east.points = [cx + r * 0.85, cy, cx + r, cy]

        for line, clk in zip(self._hand_lines, self.phase_clocks):
            a = clk.current_angle
            ex = cx + r * np.cos(a)
            ey = cy + r * np.sin(a)
            line.points = [cx, cy, ex, ey]

        self.hub.pos = (cx - 2, cy - 2)


# =============================================================================
# C1 - CONTROLLER (N clocks, master scaler, single tick loop)
# =============================================================================
class C1_FundamentalFisycsApp(App):
    # Intrinsic rate ratios per layer. Spread chosen so adjacent layers stay
    # visually distinct and the full ensemble never periodically resyncs.
    # Top layer (closer to viewer) sweeps fastest; bottom slowest.
    LAYER_RATE_RATIOS = [0.7, 1.0, 1.3, 1.6, 2.0]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.master_rate = 1.5  # rad/s base; multiplied by each clock's ratio

    def build(self):
        try:
            self.root = FloatLayout()
            self.model = A1_FieldModel()
            gz = self.model.gz

            # ---- Renderer ----
            self.renderer = B1_HybridRenderer(model=self.model, size_hint=(1, 1))

            # ---- N per-layer clocks, each a hub for its own subscribers ----
            self.phase_clocks = []
            for k in range(gz):
                ratio = (
                    self.LAYER_RATE_RATIOS[k]
                    if k < len(self.LAYER_RATE_RATIOS) else 1.0
                )
                clk = A2_PhaseClock(name=f"L{k}", rate_ratio=ratio)
                # Reticulation first so texture refresh sees post-snap positions
                clk.subscribe(LayerReticulationParticle(self.model, k))
                clk.subscribe(LayerTextureParticle(self.renderer, k))
                self.phase_clocks.append(clk)

            # ---- Indicator: one face, N colored hands ----
            hand_colors = self._build_hand_colors(gz)
            self.indicator = B3_MultiPhaseIndicator(
                clocks=self.phase_clocks,
                hand_colors=hand_colors,
                size_hint=(0.20, 0.09),
                pos_hint={'right': 0.98, 'top': 0.99},
            )

            # ---- Compact UI ----
            self.ui = B2_SpineOfNightUI(
                model=self.model,
                get_master_rate=lambda: self.master_rate,
                set_master_rate=lambda v: setattr(self, 'master_rate', v),
                size_hint=(1, 0.4),
                pos_hint={'y': 0.0},
            )

            self.root.add_widget(self.renderer)
            self.root.add_widget(self.indicator)
            self.root.add_widget(self.ui)

            Clock.schedule_interval(self._tick, 1.0 / 60.0)
            ratios_str = ", ".join(
                f"L{k}:{r:.2f}" for k, r in enumerate(self.LAYER_RATE_RATIOS[:gz])
            )
            logger.info(f"C1: {gz} clocks, ratios = [{ratios_str}]")
            return self.root
        except Exception as e:
            logger.critical(f"C1 build failed: {e}")
            raise

    def _build_hand_colors(self, gz):
        """Match each hand to its layer's depth color so the indicator
        speaks the same visual language as the cylinder."""
        cols = []
        for k in range(gz):
            d = k / max(gz - 1, 1)
            r = 0.4 + 0.5 * d
            g = 0.25 + 0.15 * d
            b = 0.65 + 0.35 * (1.0 - d)
            cols.append((r, g, b, 0.95))
        return cols

    def _tick(self, dt):
        # 1) continuous physics (Laplacian, noise, curl, gravity)
        self.model.step_continuous(dt)
        # 2) each clock advances at master * its own ratio, dispatches its hub
        for clk in self.phase_clocks:
            clk.rate = self.master_rate * clk.rate_ratio
            clk.tick(dt)
        # 3) renderer pushes vertex positions; textures are already current
        self.renderer.render_geometry()
        # 4) indicator samples all clocks
        self.indicator.refresh()
        # 5) UI readouts
        self.ui.refresh_readouts(self.phase_clocks)


if __name__ == "__main__":
    C1_FundamentalFisycsApp().run()
