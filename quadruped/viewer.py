"""How the simulation looks: scene styling, a follow camera, and a heads-up display.

Everything here is visual only. Colors and textures don't enter the physics, so a styled
scene steps exactly like the plain one used for training.

Two ways to see the robot share this module:
- frames for GIFs, rendered without a window (PyBullet's software renderer) with the HUD
  drawn on top (`Renderer`), and
- the live PyBullet window, where the HUD is debug text and lines in the 3D scene (`LiveHud`).
"""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pybullet as p

from quadruped.robot import A1, LEGS

# Scene palette (RGB 0-255).
GROUND, GROUND_ALT, GRID_LINE = (240, 239, 233), (228, 227, 219), (204, 202, 192)
SKY_TOP, SKY_HORIZON = (196, 216, 240), (244, 246, 249)
BODY, JOINT, LEG = (72, 78, 94), (205, 208, 214), (98, 106, 126)
FOOT_UP, FOOT_DOWN = (120, 125, 135), (235, 104, 52)
INK, INK_SOFT, PANEL = (11, 11, 11), (82, 81, 78), (252, 252, 251)
BLUE, ORANGE, TRACK = (42, 120, 214), (235, 104, 52), (225, 224, 217)

CAMERAS = {  # name: (distance m, yaw offset deg, pitch deg, turns with the robot)
    "chase": (1.5, -55.0, -18.0, True),
    "side": (1.4, 0.0, -10.0, False),
    "front": (1.5, 125.0, -15.0, True),
    "top": (2.6, 0.0, -80.0, False),
}
MAX_SPEED_SHOWN = 1.0  # m/s, full scale of the HUD speed bar
LIGHT_DIRECTION = [0.25, -0.35, 1.0]  # from the scene toward the light
SHADOW_SHIFT = 0.5  # shadow offset per metre of height, opposite the light
# PyBullet window: size and a sky-colored background.
WINDOW_OPTIONS = (
    "--width=1280 --height=800 "
    f"--background_color_red={SKY_HORIZON[0] / 255:.3f} "
    f"--background_color_green={SKY_HORIZON[1] / 255:.3f} "
    f"--background_color_blue={SKY_HORIZON[2] / 255:.3f}"
)
LIVE_HUD_EVERY = 5  # steps between text updates in the window (10 Hz)


def _rgba(color: tuple[int, int, int]) -> list[float]:
    return [c / 255 for c in color] + [1.0]


def _ground_texture() -> Path:
    """A 2 m x 2 m ground tile: faint checker with a 1 m grid, saved as a PNG."""
    from PIL import Image, ImageDraw

    path = Path(tempfile.gettempdir()) / "quadruped_ground_v1.png"
    if not path.exists():
        size = 512
        tile = Image.new("RGB", (size, size), GROUND)
        draw = ImageDraw.Draw(tile)
        half = size // 2
        draw.rectangle([0, 0, half - 1, half - 1], fill=GROUND_ALT)
        draw.rectangle([half, half, size - 1, size - 1], fill=GROUND_ALT)
        for k in (0, half):  # a line every metre
            draw.rectangle([k, 0, k + 3, size], fill=GRID_LINE)
            draw.rectangle([0, k, size, k + 3], fill=GRID_LINE)
        tile.save(path)
    return path


def style_scene(robot: A1) -> None:
    """Recolor the ground and the robot. Visual only."""
    bc = robot.bc
    texture = bc.loadTexture(str(_ground_texture()))
    bc.changeVisualShape(robot.plane, -1, textureUniqueId=texture, rgbaColor=[1, 1, 1, 1])
    bc.changeVisualShape(robot.id, -1, textureUniqueId=-1, rgbaColor=_rgba(BODY))
    for link in range(bc.getNumJoints(robot.id)):
        name = bc.getJointInfo(robot.id, link)[12].decode()
        if name.endswith("_toe"):
            color = FOOT_UP
        elif name.endswith(("_hip", "_upper_shoulder")):
            color = JOINT
        elif name.endswith(("_upper", "_lower")):
            color = LEG
        else:
            continue
        bc.changeVisualShape(robot.id, link, rgbaColor=_rgba(color))


def setup_window(bc) -> None:
    """Clean PyBullet window: no side panels, shadows on, keys left to the viewer."""
    bc.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    bc.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
    bc.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    for preview in (
        p.COV_ENABLE_RGB_BUFFER_PREVIEW,
        p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
        p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW,
    ):
        bc.configureDebugVisualizer(preview, 0)


def show_foot_contacts(robot: A1, contacts) -> None:
    """Light up the toes that are on the ground."""
    for toe, down in zip(robot.toe_ids, contacts, strict=True):
        robot.bc.changeVisualShape(robot.id, toe, rgbaColor=_rgba(FOOT_DOWN if down else FOOT_UP))


@dataclass
class HudState:
    """What the HUD shows for one frame."""

    time_s: float = 0.0
    speed: float = 0.0  # body-frame forward speed, m/s
    v_cmd: float = 0.0
    yaw: float = 0.0  # rad
    heading_cmd: float | None = None  # rad; None when the policy has no heading target
    foot_contacts: tuple = (True, True, True, True)  # FR, FL, RR, RL
    pushed_ago_s: float = 99.0  # seconds since the last push
    title: str = "Unitree A1"
    notes: list[str] = field(default_factory=list)  # extra lines (key hints, status)


class FollowCamera:
    """A camera that trails the robot smoothly instead of being bolted to it."""

    def __init__(self, mode: str = "chase", smoothing: float = 0.08):
        self.mode = mode
        self.smoothing = smoothing
        self.target: np.ndarray | None = None
        self.yaw: float | None = None

    def cycle(self) -> str:
        names = list(CAMERAS)
        self.mode = names[(names.index(self.mode) + 1) % len(names)]
        self.yaw = None
        return self.mode

    def update(self, robot: A1) -> tuple[list[float], float, float, float]:
        """Returns (target position, distance, yaw deg, pitch deg) for this frame."""
        distance, yaw_offset, pitch, turns = CAMERAS[self.mode]
        x, y, _ = robot.base_position()
        goal = np.array([x, y, 0.22])
        goal_yaw = yaw_offset + (np.degrees(robot.yaw()) if turns else 0.0)
        if self.target is None or self.yaw is None:
            self.target, self.yaw = goal, goal_yaw
        else:
            self.target += self.smoothing * (goal - self.target)
            turn = (goal_yaw - self.yaw + 180) % 360 - 180  # shortest way round
            self.yaw += 0.5 * self.smoothing * turn
        return self.target.tolist(), distance, self.yaw, pitch


class Renderer:
    """Frames without a window: styled scene, soft sky, distance haze, and a drawn HUD."""

    def __init__(self, robot: A1, width: int = 640, height: int = 400, camera: str = "chase"):
        self.robot = robot
        self.width, self.height = width, height
        self.camera = FollowCamera(camera)
        self.near, self.far = 0.05, 40.0
        rows = np.linspace(0.0, 1.0, height)[:, None, None]
        # Sky: a vertical gradient, used wherever the renderer hit nothing.
        self.sky = (1 - rows) * np.array(SKY_TOP) + rows * np.array(SKY_HORIZON)
        self.sky = np.broadcast_to(self.sky, (height, width, 3))

    def _to_pixels(self, points: np.ndarray, view, proj) -> np.ndarray:
        """Project world points (n, 3) to pixel coordinates (n, 2)."""
        view_m = np.array(view).reshape(4, 4).T  # PyBullet matrices are column-major
        proj_m = np.array(proj).reshape(4, 4).T
        clip = (proj_m @ view_m @ np.c_[points, np.ones(len(points))].T).T
        ndc = clip[:, :2] / clip[:, 3:4]
        return np.c_[(ndc[:, 0] + 1) / 2 * self.width, (1 - ndc[:, 1]) / 2 * self.height]

    def _shadow(self, view, proj) -> np.ndarray:
        """Soft shadow under the trunk and feet: darkening factor per pixel, (height, width).

        Drawn by projecting ground-plane shapes into the image and blurring them.
        """
        from PIL import Image, ImageDraw, ImageFilter

        layer = Image.new("L", (self.width, self.height), 0)
        draw = ImageDraw.Draw(layer)
        bc, robot = self.robot.bc, self.robot
        pos, yaw = robot.base_position(), robot.yaw()
        offset = -SHADOW_SHIFT * pos[2] * np.array(LIGHT_DIRECTION[:2])  # away from the light
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)

        def blob(center, half_length: float, half_width: float, turn: float, strength: float):
            local = np.c_[half_length * np.cos(angles), half_width * np.sin(angles)]
            rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
            ring = center + local @ rot.T
            points = self._to_pixels(np.c_[ring, np.full(len(ring), 0.001)], view, proj)
            draw.polygon([tuple(xy) for xy in points], fill=round(255 * strength))

        blob(pos[:2] + offset, 0.30, 0.15, yaw, 0.20)
        for toe in robot.toe_ids:
            toe_pos = np.array(bc.getLinkState(robot.id, toe)[0])
            near = float(np.clip(1 - (toe_pos[2] - 0.02) / 0.10, 0.0, 1.0))  # fades as it lifts
            blob(toe_pos[:2] + offset * toe_pos[2] / pos[2], 0.05, 0.05, 0.0, 0.30 * near)
        blurred = layer.filter(ImageFilter.GaussianBlur(self.width / 110))
        return np.asarray(blurred, dtype=np.float64) / 255

    def frame(self, hud: HudState | None = None) -> np.ndarray:
        """RGB frame (height, width, 3) uint8 of the current simulation state."""
        bc = self.robot.bc
        target, distance, yaw, pitch = self.camera.update(self.robot)
        view = bc.computeViewMatrixFromYawPitchRoll(target, distance, yaw, pitch, 0, 2)
        proj = bc.computeProjectionMatrixFOV(45, self.width / self.height, self.near, self.far)
        _, _, rgba, depth, mask = bc.getCameraImage(
            self.width,
            self.height,
            view,
            proj,
            shadow=0,  # the software renderer's shadows break away from the origin; see _shadow
            lightDirection=LIGHT_DIRECTION,
            lightColor=[1.0, 1.0, 1.0],
            lightAmbientCoeff=0.52,
            lightDiffuseCoeff=0.38,
            lightSpecularCoeff=0.08,
            renderer=p.ER_TINY_RENDERER,
        )
        shape = (self.height, self.width)
        rgb = np.asarray(rgba, dtype=np.float64).reshape(*shape, 4)[:, :, :3]
        depth = np.asarray(depth).reshape(shape)
        mask = np.asarray(mask).reshape(shape)
        ground = mask == self.robot.plane
        rgb = rgb * (1 - self._shadow(view, proj) * ground)[:, :, None]
        # Depth buffer -> metres, then fade distant ground into the horizon color.
        metres = self.far * self.near / (self.far - (self.far - self.near) * depth)
        haze = np.clip((metres - 2.5) / 9.0, 0.0, 1.0)[:, :, None] ** 0.8
        rgb = (1 - haze) * rgb + haze * np.array(SKY_HORIZON)
        rgb = np.where((mask < 0)[:, :, None], self.sky, rgb)
        frame = rgb.astype(np.uint8)
        return frame if hud is None else draw_hud(frame, hud)


def _font(size: int, bold: bool = False):
    from matplotlib import font_manager
    from PIL import ImageFont

    path = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    )
    return ImageFont.truetype(path, size)


def draw_hud(frame: np.ndarray, hud: HudState) -> np.ndarray:
    """Draw the heads-up display onto a frame: speed vs target, heading, feet, time."""
    from PIL import Image, ImageDraw

    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    scale = image.width / 640
    small, regular, big = (_font(round(s * scale)) for s in (11, 13, 26))
    bold = _font(round(13 * scale), bold=True)

    def s(value: float) -> int:
        return round(value * scale)

    # Panel, top left.
    pad, panel_w = s(12), s(212)
    panel_h = s(128 + 16 * len(hud.notes))
    draw.rounded_rectangle(
        [pad, pad, pad + panel_w, pad + panel_h],
        radius=s(10),
        fill=(*PANEL, 232),
        outline=(*INK, 26),
        width=1,
    )
    x0, y = pad + s(14), pad + s(10)
    draw.text((x0, y), hud.title, font=bold, fill=INK)
    clock = f"{hud.time_s:5.1f} s"
    draw.text((pad + panel_w - s(14), y), clock, font=regular, fill=INK_SOFT, anchor="ra")

    # Speed: big number, target beside it, and a bar with a target tick.
    y += s(22)
    draw.text((x0, y), f"{hud.speed:.2f}", font=big, fill=INK)
    draw.text((x0 + s(74), y + s(13)), "m/s", font=regular, fill=INK_SOFT)
    target = f"target {hud.v_cmd:.2f}"
    draw.text((pad + panel_w - s(14), y + s(13)), target, font=regular, fill=INK_SOFT, anchor="ra")
    y += s(40)
    bar_w = panel_w - s(28)
    draw.rounded_rectangle([x0, y, x0 + bar_w, y + s(6)], radius=s(3), fill=TRACK)
    filled = bar_w * float(np.clip(hud.speed / MAX_SPEED_SHOWN, 0.0, 1.0))
    if filled > s(3):
        draw.rounded_rectangle([x0, y, x0 + filled, y + s(6)], radius=s(3), fill=BLUE)
    tick = x0 + bar_w * float(np.clip(hud.v_cmd / MAX_SPEED_SHOWN, 0.0, 1.0))
    draw.rectangle([tick - s(1), y - s(4), tick + s(1), y + s(10)], fill=INK)

    # Feet (top view: front at the top) and heading compass.
    y += s(22)
    draw.text((x0, y), "feet", font=small, fill=INK_SOFT)
    spots = {"FL": (0, 0), "FR": (1, 0), "RL": (0, 1), "RR": (1, 1)}
    for leg, down in zip(LEGS, hud.foot_contacts, strict=True):
        col, row = spots[leg]
        cx, cy = x0 + s(40) + col * s(18), y + s(4) + row * s(16)
        box = [cx - s(6), cy - s(6), cx + s(6), cy + s(6)]
        if down:
            draw.ellipse(box, fill=ORANGE)
        else:
            draw.ellipse(box, outline=(*INK_SOFT, 160), width=max(1, s(1.5)))
    cx, cy, radius = pad + panel_w - s(40), y + s(12), s(17)
    draw.text((cx - radius - s(8), y), "heading", font=small, fill=INK_SOFT, anchor="ra")
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=TRACK, width=s(2))
    if hud.heading_cmd is not None:  # target: a tick on the rim
        ux, uy = -np.sin(hud.heading_cmd), -np.cos(hud.heading_cmd)
        inner, outer = radius - s(4), radius + s(3)
        rim = [cx + inner * ux, cy + inner * uy, cx + outer * ux, cy + outer * uy]
        draw.line(rim, fill=INK, width=s(3))
    # Needle: up = world +x, left = world +y, like a map seen from above.
    ux, uy = -np.sin(hud.yaw), -np.cos(hud.yaw)
    needle = [cx, cy, cx + (radius - s(4)) * ux, cy + (radius - s(4)) * uy]
    draw.line(needle, fill=BLUE, width=s(3))
    draw.ellipse([cx - s(2.5), cy - s(2.5), cx + s(2.5), cy + s(2.5)], fill=BLUE)

    y += s(36)
    for note in hud.notes:
        draw.text((x0, y), note, font=small, fill=INK_SOFT)
        y += s(15)

    if hud.pushed_ago_s < 0.6:  # flash a badge right after a push
        alpha = int(255 * (1 - hud.pushed_ago_s / 0.6))
        box = [image.width - pad - s(64), pad, image.width - pad, pad + s(26)]
        draw.rounded_rectangle(box, radius=s(8), fill=(*ORANGE, alpha))
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        draw.text(center, "PUSH", font=bold, fill=(255, 255, 255, alpha), anchor="mm")

    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


class LiveHud:
    """The HUD inside the PyBullet window: text above the robot, a command arrow, a trail."""

    def __init__(self, robot: A1, camera: str = "chase"):
        self.robot = robot
        self.bc = robot.bc
        self.camera = FollowCamera(camera)
        self.free_camera = False  # True: the mouse controls the camera
        self.text_ids = [-1, -1]
        self.arrow_id = -1
        self.last_trail: np.ndarray | None = None

    def update(self, hud: HudState, step: int) -> None:
        if not self.free_camera:
            target, distance, yaw, pitch = self.camera.update(self.robot)
            self.bc.resetDebugVisualizerCamera(distance, yaw, pitch, target)
        if step % LIVE_HUD_EVERY:
            return
        pos = self.robot.base_position()
        heading = "" if hud.heading_cmd is None else f"   heading {np.degrees(hud.yaw):+.0f} deg"
        lines = [
            f"{hud.speed:.2f} m/s   target {hud.v_cmd:.2f}{heading}",
            "   ".join(hud.notes),
        ]
        for i, line in enumerate(lines):
            self.text_ids[i] = self.bc.addUserDebugText(
                line or " ",
                (pos + [0, 0, 0.42 - 0.07 * i]).tolist(),
                textColorRGB=[c / 255 for c in (INK if i == 0 else INK_SOFT)],
                textSize=1.3 if i == 0 else 1.0,
                replaceItemUniqueId=self.text_ids[i],
            )
        # Arrow on the ground: where the robot is asked to go, as long as the speed target.
        direction = hud.yaw if hud.heading_cmd is None else hud.heading_cmd
        start = np.array([pos[0], pos[1], 0.02])
        reach = 0.3 + 0.9 * hud.v_cmd
        end = start + reach * np.array([np.cos(direction), np.sin(direction), 0.0])
        self.arrow_id = self.bc.addUserDebugLine(
            start.tolist(),
            end.tolist(),
            lineColorRGB=[c / 255 for c in BLUE],
            lineWidth=4,
            replaceItemUniqueId=self.arrow_id,
        )
        # Trail: a short-lived line segment for every 5 cm travelled.
        if self.last_trail is None or np.linalg.norm(start - self.last_trail) > 0.05:
            if self.last_trail is not None:
                self.bc.addUserDebugLine(
                    self.last_trail.tolist(),
                    start.tolist(),
                    lineColorRGB=[c / 255 for c in ORANGE],
                    lineWidth=2,
                    lifeTime=12,
                )
            self.last_trail = start

    def reset(self) -> None:
        self.last_trail = None
