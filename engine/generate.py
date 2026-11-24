"""Build an original high-craft character using the pinned YSM AI Engine.

Supports both the legacy 5-field schema and the extended character blueprint
(proportions, 12 hairstyles, 15 outfits, expressive anime eyes, 20 sculpted
accessories, mirrored custom details, and 4-view SSAO turnaround rendering).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from ysm_engine.builder import (
    YSMModel,
    make_hgradient_patch,
    make_vgradient_patch,
    parse_color,
    shade_color,
)
from ysm_engine.package import package_all
from ysm_engine.renderer import BedrockScene, render_view

ROOT = Path(__file__).resolve().parent

HAIR_STYLES = {
    "bob", "long", "twintails", "ponytail", "high_ponytail",
    "braids", "hime_cut", "short_spiky", "bun", "drill_twintails",
    "wavy_long", "hood",
}
OUTFIT_STYLES = {
    "maid", "sailor", "gothic", "kimono", "hanfu",
    "cyber", "knight", "mage", "idol", "hoodie",
    "coat", "dress", "ranger", "armor", "streetwear",
}
PROPORTIONS = {"standard", "slim", "chibi", "tall"}
BANGS_STYLES = {"split", "blunt", "side_swept", "wispy"}
EYE_STYLES = {"anime_large", "sharp_cool", "gentle_droop", "starry", "heterochromia"}
EXPRESSIONS = {"smile", "cool", "cheerful", "shy", "smirk"}
ACCESSORIES = {
    "cat_ears", "fox_ears", "rabbit_ears", "dragon_horns", "demon_horns",
    "halo", "wings_angel", "wings_dragon", "wings_fairy",
    "cat_tail", "fox_tail", "dragon_tail",
    "witch_hat", "beret", "crown", "headphones", "glasses",
    "ribbon_bow", "cape", "scarf",
}
REQUIRED_PALETTE = {"skin", "hair", "eyes", "primary", "secondary", "accent", "boots"}
OPTIONAL_PALETTE = {"hair_tip", "eye_alt", "stockings"}
ALL_PALETTE = REQUIRED_PALETTE | OPTIONAL_PALETTE
ALLOWED_BONES = {
    "Head", "HairBack", "HairBackLower", "HairSideRight", "HairSideLeft",
    "Body", "Waist", "RightArm", "LeftArm", "RightHand", "LeftHand",
    "RightLeg", "LeftLeg", "Skirt", "SkirtFront", "SkirtBack",
}
PATTERNS = {"solid", "gradient", "stripe", "glow"}
HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _extract_json_object(text: str) -> str:
    text = text.strip()
    if "```" in text:
        blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text)
        for blk in blocks:
            blk = blk.strip()
            if blk.startswith("{") and blk.endswith("}"):
                return blk
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _norm_hex(val: object, fallback: str) -> str:
    if isinstance(val, str):
        s = val.strip()
        if not s.startswith("#") and len(s) == 6:
            s = "#" + s
        if HEX_RE.fullmatch(s):
            return s.upper()
    return fallback


def read_design(text: str) -> dict:
    raw = _extract_json_object(text)
    spec = json.loads(raw)
    if not isinstance(spec, dict):
        raise ValueError("design must be a JSON object")

    name = str(spec.get("name", "")).strip()
    if not 1 <= len(name) <= 80:
        raise ValueError("name must have 1 to 80 characters")

    hair = str(spec.get("hair", "long")).strip().lower()
    if hair not in HAIR_STYLES:
        raise ValueError(f"unknown hair silhouette: {hair}")

    outfit = str(spec.get("outfit", "dress")).strip().lower()
    if outfit not in OUTFIT_STYLES:
        raise ValueError(f"unknown outfit silhouette: {outfit}")

    raw_palette = spec.get("palette")
    if not isinstance(raw_palette, dict) or not REQUIRED_PALETTE.issubset(raw_palette.keys()):
        raise ValueError("expected seven required palette colors")
    palette: dict[str, str] = {}
    for k in REQUIRED_PALETTE:
        v = raw_palette[k]
        if not isinstance(v, str) or not HEX_RE.fullmatch(v.strip()):
            raise ValueError(f"palette.{k} must be #RRGGBB")
        palette[k] = v.strip().upper()
    palette["hair_tip"] = _norm_hex(raw_palette.get("hair_tip"), shade_color(palette["hair"], 0.78))
    palette["eye_alt"] = _norm_hex(raw_palette.get("eye_alt"), palette["eyes"])
    palette["stockings"] = _norm_hex(raw_palette.get("stockings"), shade_color(palette["secondary"], 0.88))

    proportions = str(spec.get("proportions", "standard")).strip().lower()
    if proportions not in PROPORTIONS:
        proportions = "standard"

    bangs = str(spec.get("bangs", "split")).strip().lower()
    if bangs not in BANGS_STYLES:
        bangs = "split"

    eyes_style = str(spec.get("eyes_style", "anime_large")).strip().lower()
    if eyes_style not in EYE_STYLES:
        eyes_style = "anime_large"

    expression = str(spec.get("expression", "smile")).strip().lower()
    if expression not in EXPRESSIONS:
        expression = "smile"

    ahoge = bool(spec.get("ahoge", False))

    raw_acc = spec.get("accessories", [])
    if not isinstance(raw_acc, list):
        raw_acc = []
    accessories = [str(a).strip().lower() for a in raw_acc if str(a).strip().lower() in ACCESSORIES][:6]

    raw_details = spec.get("details", [])
    if not isinstance(raw_details, list) or len(raw_details) > 32:
        raise ValueError("expected at most 32 accessory parts")
    details = []
    for d in raw_details:
        if not isinstance(d, dict):
            raise ValueError("detail entry must be an object")
        bone = str(d.get("bone", ""))
        color = str(d.get("color", ""))
        if bone not in ALLOWED_BONES or color not in ALL_PALETTE:
            raise ValueError("unknown accessory color or bone")
        parsed_vecs = {}
        for field, lo, hi in (("origin", -14.0, 42.0), ("size", 0.12, 14.0), ("rotation", -75.0, 75.0)):
            vals = d.get(field)
            if not isinstance(vals, list) or len(vals) != 3 or any(
                type(x) not in (int, float) or not math.isfinite(x) for x in vals
            ):
                raise ValueError(f"accessory {field} must be 3 finite numbers")
            parsed_vecs[field] = [_clamp(x, lo, hi) for x in vals]
        pattern = str(d.get("pattern", "gradient")).strip().lower()
        if pattern not in PATTERNS:
            pattern = "gradient"
        details.append({
            "bone": bone,
            "origin": parsed_vecs["origin"],
            "size": parsed_vecs["size"],
            "rotation": parsed_vecs["rotation"],
            "color": color,
            "mirror": bool(d.get("mirror", False)),
            "pattern": pattern,
        })

    return {
        "name": name,
        "hair": hair,
        "outfit": outfit,
        "proportions": proportions,
        "bangs": bangs,
        "eyes_style": eyes_style,
        "expression": expression,
        "ahoge": ahoge,
        "accessories": accessories,
        "palette": palette,
        "details": details,
    }


def rig(model: YSMModel):
    bones = [
        ("All", None, (0, 0, 0)),
        ("Waist", "All", (0, 14, 0)),
        ("Body", "Waist", (0, 14, 0)),
        ("AllHead", "Body", (0, 24.3, 0)),
        ("Head", "AllHead", (0, 24.3, 0)),
        ("ViewLocator", "Head", (0, 29, 0)),
        ("EyeRight", "Head", (-1.28, 28.4, -3.12)),
        ("EyeLeft", "Head", (1.28, 28.4, -3.12)),
        ("HairBack", "Head", (0, 31.5, 2.65)),
        ("HairBackLower", "HairBack", (0, 25, 2.9)),
        ("HairSideRight", "Head", (-3.2, 30, 0)),
        ("HairSideLeft", "Head", (3.2, 30, 0)),
        ("Skirt", "Waist", (0, 15, 0)),
        ("SkirtFront", "Skirt", (0, 15, -1.7)),
        ("SkirtBack", "Skirt", (0, 15, 1.7)),
        ("SkirtTailRight", "Skirt", (-2, 15, 0)),
        ("SkirtTailLeft", "Skirt", (2, 15, 0)),
        ("ElytraLocator", "Body", (0, 23, 1.8)),
        ("BackpackLocator", "Body", (0, 20, 1.8)),
    ]
    for side, sign in (("Right", -1), ("Left", 1)):
        x = 3.65 * sign
        bones.extend([
            (side + "Arm", "Body", (x, 23.2, 0)),
            (side + "Hand", side + "Arm", (x, 16.7, 0)),
            (side + "HandLocator", side + "Hand", (x, 13.35, -0.4)),
            (side + "Leg", "Waist", (1.25 * sign, 14, 0)),
            (side + "ShoulderLocator", "Body", (x, 24, 0)),
        ])
    for bone, parent, pivot in bones:
        model.add_bone(bone, parent, pivot)


def stripe_patch(base_hex: str, accent_hex: str):
    def paint(_face, w, h):
        pixels = make_vgradient_patch(w, h, shade_color(base_hex, 1.1), shade_color(base_hex, 0.72), mid_color=base_hex)
        acc = parse_color(accent_hex)
        band = max(1, h // 6)
        pixels[h - band * 2 : h - band, :] = acc
        return pixels
    return paint


def glow_patch(base_hex: str):
    def paint(_face, w, h):
        return make_vgradient_patch(w, h, shade_color(base_hex, 1.45), shade_color(base_hex, 1.05), mid_color=shade_color(base_hex, 1.3))
    return paint


def hair_ombre_patch(top_hex: str, tip_hex: str):
    def paint(_face, w, h):
        return make_vgradient_patch(w, h, shade_color(top_hex, 1.12), tip_hex, mid_color=top_hex)
    return paint


def make_sculptor(model: YSMModel, palette: dict[str, str]):
    def block(bone, origin, size, color, rotation=None, painter=None, scale=None, mirror=False, pattern="gradient"):
        pigment = palette[color] if color in palette else color
        if painter is None and pattern == "stripe":
            painter = stripe_patch(pigment, palette["accent"])
        elif painter is None and pattern == "glow":
            painter = glow_patch(pigment)

        vgrad = None
        if painter is None:
            if pattern == "solid":
                vgrad = (pigment, pigment, pigment)
            else:
                vgrad = (shade_color(pigment, 1.14), pigment, shade_color(pigment, 0.64))

        kwargs = dict(rotation=rotation, face_painter=painter, uv_scale=scale)
        if vgrad is not None:
            kwargs["vgradient3"] = vgrad

        if mirror:
            if bone.startswith("Right"):
                r_bone, l_bone = bone, "Left" + bone[5:]
            elif bone.startswith("Left"):
                r_bone, l_bone = "Right" + bone[4:], bone
            else:
                r_bone, l_bone = bone, bone
            model.add_mirrored_cube(r_bone, l_bone, origin, size, **kwargs)
        else:
            model.add_cube(bone, origin, size, **kwargs)
    return block


def face_patch(skin_hex: str, expression: str):
    def paint(face, w, h):
        lip = shade_color(skin_hex, 0.66)
        pixels = make_vgradient_patch(
            w, h, shade_color(skin_hex, 0.84), shade_color(skin_hex, 0.94), mid_color=skin_hex
        )
        if face == "north":
            # Soft blush gradient on cheeks
            skin_rgb = np.array(parse_color(skin_hex), dtype=np.float32)
            blush_rgb = np.array((236, 128, 140, 255), dtype=np.float32)
            strength = 0.34 if expression == "shy" else 0.22
            cheek = (skin_rgb * (1.0 - strength) + blush_rgb * strength).astype(np.uint8)
            for cx in (0.19, 0.69):
                y0, y1 = int(h * 0.59), int(h * 0.67)
                x0, x1 = int(w * cx), int(w * (cx + 0.13))
                pixels[y0:y1, x0:x1] = cheek
            # Subtle nose dot
            ny, nx = int(h * 0.64), int(w * 0.50)
            pixels[ny : ny + max(1, h // 48), nx : nx + max(1, w // 48)] = shade_color(skin_hex, 0.80)
            # Expression mouth
            my = int(h * 0.78)
            mh = max(1, h // 32)
            if expression == "cheerful":
                pixels[my : my + mh * 2, int(w * 0.42) : int(w * 0.58)] = (218, 108, 118, 255)
                pixels[my : my + mh, int(w * 0.44) : int(w * 0.56)] = (255, 245, 245, 255)
            elif expression == "smirk":
                pixels[my : my + mh, int(w * 0.45) : int(w * 0.57)] = lip
                pixels[my - mh : my, int(w * 0.55) : int(w * 0.60)] = lip
            elif expression == "cool":
                pixels[my : my + mh, int(w * 0.45) : int(w * 0.55)] = lip
            else:
                pixels[my : my + mh, int(w * 0.43) : int(w * 0.57)] = lip
        return pixels
    return paint


def eye_patch(iris_hex: str, eye_style: str):
    def paint(_face, w, h):
        y, x = np.mgrid[0:h, 0:w]
        x = (x + 0.5) / w
        y = (y + 0.5) / h
        image = make_vgradient_patch(w, h, "#C4B4BE", "#FFFDF9")
        iris_h = 0.52 if eye_style != "sharp_cool" else 0.44
        iris_w = 0.30 if eye_style != "sharp_cool" else 0.27
        inside = ((x - 0.52) / iris_w) ** 2 + ((y - 0.53) / iris_h) ** 2 < 1.0
        glow = make_vgradient_patch(w, h, shade_color(iris_hex, 0.34), shade_color(iris_hex, 1.48), mid_color=iris_hex)
        image[inside] = glow[inside]
        # Pupil
        pupil = ((x - 0.52) / 0.115) ** 2 + ((y - 0.50) / 0.28) ** 2 < 1.0
        image[pupil] = (28, 22, 34, 255)
        # Main & secondary catchlights
        image[((x - 0.41) / 0.105) ** 2 + ((y - 0.36) / 0.14) ** 2 < 1.0] = (255, 252, 255, 255)
        image[((x - 0.63) / 0.055) ** 2 + ((y - 0.68) / 0.075) ** 2 < 1.0] = (255, 248, 255, 255)
        if eye_style == "starry":
            star = (np.abs(x - 0.52) < 0.04) & (np.abs(y - 0.55) < 0.12) | (
                (np.abs(x - 0.52) < 0.10) & (np.abs(y - 0.55) < 0.05)
            )
            image[star] = (255, 252, 220, 255)
        # Upper lash line
        lash_curve = 0.20 + (x - 0.50) ** 2 * (0.72 if eye_style == "gentle_droop" else 0.52)
        if eye_style == "sharp_cool":
            lash_curve = 0.24 + (x - 0.50) ** 2 * 0.40
        image[y < lash_curve] = (34, 24, 38, 255)
        # Subtle lower lash
        image[(y > 0.90) & (np.abs(x - 0.52) < 0.28)] = (78, 58, 72, 255)
        return image
    return paint


def build_head(block, spec: dict):
    palette = spec["palette"]
    hair = spec["hair"]
    bangs = spec["bangs"]
    eyes_style = spec["eyes_style"]
    expression = spec["expression"]

    # Sculpted anime head + chin taper
    block("Head", (-2.9, 24.7, -3.1), (5.8, 6.0, 5.9), "skin", painter=face_patch(palette["skin"], expression), scale=10)
    block("Head", (-2.55, 24.38, -2.82), (5.1, 1.12, 5.35), "skin")

    # Expressive eyes + brows + ears
    for side, sign in (("Right", -1), ("Left", 1)):
        eye_origin = -2.38 if sign < 0 else 0.32
        iris_key = "eye_alt" if (eyes_style == "heterochromia" and side == "Left") else "eyes"
        eye_h = 1.44 if eyes_style == "anime_large" else (1.22 if eyes_style == "sharp_cool" else 1.38)
        block("Eye" + side, (eye_origin, 27.65, -3.17), (2.06, eye_h, 0.07),
              iris_key, painter=eye_patch(palette[iris_key], eyes_style), scale=14)
        brow_rot = sign * (-8 if eyes_style == "sharp_cool" else (8 if eyes_style == "gentle_droop" else 5))
        block("Head", (eye_origin, 29.26, -3.16), (1.92, 0.14, 0.07), "hair", (0, 0, brow_rot))
        block("Head", (-3.09 if sign < 0 else 2.73, 26.4, -0.2), (0.36, 1.42, 1.2), "skin")

    hood = hair == "hood"
    crown = "primary" if hood else "hair"
    ombre = hair_ombre_patch(palette["hair"], palette["hair_tip"])

    # Layered crown volume
    for i, (width, depth) in enumerate(((6.96, 6.76), (6.64, 6.44), (6.00, 5.84), (4.82, 4.94))):
        block("HairBack", (-width / 2, 30.28 + i * 0.51, -depth / 2 + 0.23), (width, 0.65, depth), crown)
    block("HairBack", (-3.32, 27.1, 1.92), (6.64, 3.85, 1.58), crown)

    # Ahoge (signature cowlick)
    if spec.get("ahoge"):
        block("Head", (-0.25, 32.35, -0.45), (0.5, 1.85, 0.45), "hair", (-18, 0, 14))
        block("Head", (0.05, 33.75, -0.78), (0.42, 1.15, 0.38), "hair", (-32, 0, 28))

    # Bangs sculpting by style
    bangs_lengths = {
        "split": (2.15, 1.62, 1.32, 0.95, 0.95, 1.28, 1.58, 2.22),
        "blunt": (2.05, 1.85, 1.78, 1.75, 1.75, 1.78, 1.85, 2.05),
        "side_swept": (2.35, 2.05, 1.72, 1.42, 1.18, 1.05, 1.25, 1.75),
        "wispy": (2.10, 1.42, 1.65, 1.08, 1.48, 1.12, 1.62, 2.15),
    }[bangs]
    for i, x in enumerate((-2.84, -2.10, -1.36, -0.58, 0.18, 0.94, 1.69, 2.39)):
        length = bangs_lengths[i]
        block("Head", (x, 31.14 - length, -3.50), (0.84, length, 0.66), "hair", (3, 0, (x - 0.35) * 4.5), painter=ombre)

    # Side locks
    side_len = {
        "bob": 3.45, "long": 8.6, "twintails": 5.2, "ponytail": 3.8, "high_ponytail": 4.2,
        "braids": 7.2, "hime_cut": 6.4, "short_spiky": 2.4, "bun": 3.6,
        "drill_twintails": 5.0, "wavy_long": 8.9, "hood": 2.8,
    }[hair]
    for side, sign in (("Right", -1), ("Left", 1)):
        bone = "HairSide" + side
        for i in range(5):
            x = sign * (2.86 + i * 0.11)
            height = side_len - i * (0.12 if hair == "hime_cut" else 0.28)
            block(bone, (x - 0.38, 30.18 - height, -2.01 + i * 0.68), (0.78, height, 0.78),
                  crown, (i * 2, 0, sign * (4 + i * 1.6)), painter=None if hood else ombre)

        if hair == "braids":
            for i in range(7):
                w = 0.92 - i * 0.075
                x = sign * (2.94 + i * 0.07)
                block(bone, (x - w / 2, 27.4 - i * 0.92, -2.34), (w, 1.06, 0.78),
                      "hair", (0, 0, sign * ((-1) ** i) * 14), painter=ombre)
            block(bone, (sign * 3.34 - 0.4, 21.25, -2.38), (0.84, 0.34, 0.84), "accent")

        if hair in {"twintails", "drill_twintails"}:
            # Hair tie
            block(bone, (sign * 3.65 - 0.55, 29.8, 1.1), (1.1, 0.95, 1.1), "accent")
            segs = 7 if hair == "twintails" else 8
            for j in range(segs):
                spread = sign * (4.15 + j * (0.28 if hair == "twintails" else 0.22))
                w = (1.35 - j * 0.09) if hair == "twintails" else (1.55 - j * 0.14)
                rot_y = (j * 22 * sign) if hair == "drill_twintails" else 0
                block(bone, (spread - w / 2, 28.8 - j * 1.65, 1.25 + j * 0.18), (w, 1.85, w * 0.92),
                      "hair", (6 + j * 1.2, rot_y, sign * (10 + j * 1.5)), painter=ombre)

        if hair == "bun":
            block("HairBack", (sign * 2.55 - 0.95, 31.3, 1.35), (1.9, 1.85, 1.85), "hair", (0, 0, sign * 12))
            block("HairBack", (sign * 2.55 - 1.02, 31.1, 1.28), (2.04, 0.36, 1.98), "accent")

    # Back hair curtains
    if hair in {"long", "wavy_long", "hime_cut", "ponytail", "high_ponytail"}:
        for i in range(8):
            x = (i - 3.5) * 0.72
            base_len = 10.6 if hair in {"long", "wavy_long", "hime_cut"} else 7.4
            wave = math.sin(i * 1.2) * 0.65 if hair == "wavy_long" else 0.0
            length = base_len - abs(x) * 0.95 + wave
            block("HairBackLower", (x - 0.36, 29.3 - length, 2.60 + abs(x) * 0.16),
                  (0.78, length, 0.88), "hair", (8 if hair != "wavy_long" else 11, 0, x * 2.6), painter=ombre)
        if hair in {"ponytail", "high_ponytail"}:
            py = 30.8 if hair == "high_ponytail" else 28.2
            block("HairBack", (-0.95, py, 2.75), (1.9, 1.05, 1.25), "accent")
            for j in range(5):
                w = 1.85 - j * 0.22
                block("HairBackLower", (-w / 2, py - 1.5 - j * 1.75, 3.25 + j * 0.32), (w, 2.0, 1.15),
                      "hair", (14 + j * 3, 0, 0), painter=ombre)
    else:
        for i in range(8):
            x = (i - 3.5) * 0.76
            length = (1.9 if hair == "short_spiky" else 2.55) - abs(x) * 0.18
            block("HairBackLower", (x - 0.37, 27.31 - length, 2.35), (0.79, length, 0.78),
                  crown, (8 if hair == "short_spiky" else 6, 0, x * 3), painter=None if hood else ombre)

    if hood:
        for i, x in enumerate((-2.16, 1.37)):
            block("HairBack", (x, 33.0, -0.8), (0.9, 1.75, 1.18), "primary", (-5, 0, -10 if i else 10))
            block("HairBack", (x + 0.19, 33.28, -0.87), (0.49, 1.14, 0.14), "secondary")


def build_outfit(block, spec: dict):
    outfit = spec["outfit"]
    props = spec["proportions"]
    torso_w = 4.56 if props == "slim" else (5.12 if props == "chibi" else 4.92)
    chest_w = torso_w + 0.82

    # Base torso, chest & neck
    block("Body", (-torso_w / 2, 14.2, -1.56), (torso_w, 6.34, 3.12), "primary")
    block("Body", (-chest_w / 2, 20.35, -1.70), (chest_w, 3.42, 3.40), "primary")
    block("Body", (-0.83, 23.2, -0.87), (1.66, 1.68, 1.74), "skin")
    block("Body", (-1.22, 22.92, -1.12), (2.44, 0.62, 2.24), "secondary")

    # Waist belt / sash
    belt_color = "accent" if outfit in {"kimono", "hanfu", "idol"} else "boots"
    belt_h = 1.65 if outfit in {"kimono", "hanfu"} else 0.78
    block("Body", (-torso_w / 2 - 0.12, 15.25, -1.82), (torso_w + 0.24, belt_h, 3.64), belt_color)
    block("Body", (-0.68, 15.27, -2.02), (1.36, 0.93, 0.34), "accent")

    # Arms & legs base
    for side, sign in (("Right", -1), ("Left", 1)):
        x = 3.65 * sign
        arm = side + "Arm"
        sleeve_w = 2.48 if outfit in {"kimono", "hanfu", "mage"} else (2.15 if outfit == "hoodie" else 1.88)
        block(arm, (x - sleeve_w / 2, 17.0, -sleeve_w / 2), (sleeve_w, 6.05, sleeve_w), "primary", (0, 0, sign * 2))
        block(arm, (x - sleeve_w / 2 - 0.1, 16.85, -sleeve_w / 2 - 0.1), (sleeve_w + 0.2, 0.72, sleeve_w + 0.2), "secondary")
        block(side + "Hand", (x - 0.73, 13.55, -0.71), (1.46, 3.45, 1.42), "skin")
        if outfit in {"cyber", "knight", "armor", "gothic"}:
            block(side + "Hand", (x - 0.78, 13.45, -0.76), (1.56, 2.1, 1.52), "boots")

        leg = side + "Leg"
        lx = sign * 1.25
        # Skirted outfits show skin + stockings; pants outfits show trousers
        if outfit in {"maid", "sailor", "gothic", "idol", "dress", "mage"}:
            block(leg, (lx - 0.96, 8.8, -1.02), (1.92, 5.35, 2.04), "skin")
            block(leg, (lx - 0.99, 3.8, -1.06), (1.98, 5.2, 2.12), "stockings")
            block(leg, (lx - 1.03, 8.55, -1.10), (2.06, 0.42, 2.20), "accent")
        else:
            block(leg, (lx - 0.99, 4.0, -1.06), (1.98, 10.15, 2.12), "secondary")

        # Footwear
        boot_h = 2.4 if outfit in {"sailor", "maid", "kimono", "hanfu"} else 4.75
        block(leg, (lx - 1.04, 1.04, -1.12), (2.08, boot_h, 2.24), "boots")
        block(leg, (lx - 1.13, 0.26, -1.68), (2.26, 1.42, 2.93), "boots")
        block(leg, (lx - 1.16, 0.0, -1.75), (2.32, 0.36, 3.07), "secondary")
        block(leg, (lx - 0.91, boot_h + 0.55, -1.24), (1.82, 0.37, 0.24), "accent")

        # Pauldrons for armored/knight/ranger
        if outfit in {"armor", "knight", "ranger"}:
            for j in range(3):
                block(arm, (x - 1.22 + j * 0.09, 20.98 + j * 0.85, -1.22 + j * 0.03),
                      (2.44 - j * 0.18, 1.15, 2.44 - j * 0.06), "secondary", (0, 0, sign * (6 + j * 3)))

    # Outfit-specific high-craft details
    if outfit == "maid":
        # White frilled apron & chest bib + big waist bow
        block("Body", (-1.85, 16.2, -1.86), (3.7, 6.2, 0.34), "secondary")
        block("Body", (-1.15, 21.8, -1.96), (2.3, 0.85, 0.35), "accent")
        block("Body", (-1.8, 15.2, 1.82), (3.6, 1.9, 0.85), "secondary", (14, 0, 0))
        # Frilled pleated maid skirt
        for i in range(10):
            x = (i - 4.5) * 0.56
            block("SkirtFront", (x - 0.30, 9.6, -1.95), (0.64, 5.8, 0.62), "primary", (-12, 0, x * 4))
            block("SkirtBack", (x - 0.30, 9.5, 1.38), (0.64, 5.9, 0.68), "primary", (12, 0, x * 4))
        block("SkirtFront", (-1.65, 10.2, -2.18), (3.3, 5.1, 0.26), "secondary", (-12, 0, 0))

    elif outfit == "sailor":
        # Sailor collar & chest ribbon
        block("Body", (-2.6, 21.3, 1.65), (5.2, 2.35, 0.48), "secondary", pattern="stripe")
        block("Body", (-0.85, 20.8, -1.98), (1.7, 1.8, 0.35), "accent")
        for i in range(10):
            x = (i - 4.5) * 0.55
            block("SkirtFront", (x - 0.28, 10.3, -1.86), (0.62, 5.0, 0.58), "secondary", (-9, 0, x * 3.5), pattern="stripe")
            block("SkirtBack", (x - 0.28, 10.3, 1.32), (0.62, 5.0, 0.62), "secondary", (9, 0, x * 3.5), pattern="stripe")

    elif outfit in {"gothic", "idol", "dress"}:
        # Corset / stage lacing + multi-tier ruffled skirt
        for i in range(4):
            block("Body", (-0.9, 17.1 + i * 1.1, -1.86), (1.8, 0.26, 0.22), "accent")
        depth = 6.6 if outfit == "gothic" else 5.4
        for i in range(10):
            x = (i - 4.5) * 0.56
            block("SkirtFront", (x - 0.30, 15.2 - depth, -1.94), (0.66, depth, 0.64), "primary", (-11, 0, x * 4))
            block("SkirtBack", (x - 0.30, 15.2 - depth - 0.4, 1.32), (0.66, depth + 0.4, 0.72), "primary", (11, 0, x * 4))
            # Underskirt lace trim
            block("SkirtFront", (x - 0.28, 14.8 - depth, -2.02), (0.60, 0.75, 0.52), "secondary", (-11, 0, x * 4))

    elif outfit in {"kimono", "hanfu"}:
        # Crossed V-collar & flowing skirt panels + obi back bow
        block("Body", (-1.55, 20.1, -1.88), (1.9, 3.2, 0.32), "secondary", (0, 0, -24))
        block("Body", (-0.35, 20.1, -1.92), (1.9, 3.2, 0.32), "secondary", (0, 0, 24))
        block("Body", (-1.85, 15.4, 1.85), (3.7, 2.4, 1.05), "accent")
        for i in range(8):
            x = (i - 3.5) * 0.64
            block("SkirtFront", (x - 0.32, 6.8, -1.86), (0.68, 8.6, 0.56), "primary", (-5, 0, x * 2))
            block("SkirtBack", (x - 0.32, 6.6, 1.34), (0.68, 8.8, 0.62), "primary", (6, 0, x * 2))

    elif outfit == "cyber":
        # Techwear cropped jacket + glowing neon accents + harness
        block("Body", (-2.95, 19.6, -1.92), (5.9, 4.1, 3.84), "secondary")
        block("Body", (-2.6, 20.0, -2.02), (0.32, 3.5, 0.22), "accent", pattern="glow")
        block("Body", (2.28, 20.0, -2.02), (0.32, 3.5, 0.22), "accent", pattern="glow")
        block("Body", (-1.9, 15.8, -1.98), (3.8, 0.42, 0.28), "accent", pattern="glow")

    elif outfit in {"armor", "knight"}:
        for i in range(5):
            w = 4.86 - i * 0.30
            block("Body", (-w / 2, 18.8 + i * 0.84, -1.98 - i * 0.024),
                  (w, 0.96, 0.50), "secondary" if i % 2 else "primary")
        block("Body", (-0.62, 21.4, -2.58), (1.24, 1.24, 0.30), "accent", (0, 0, 45), pattern="glow")
        # Armored tassets
        for i in range(6):
            x = (i - 2.5) * 0.82
            block("SkirtFront", (x - 0.36, 10.6, -1.92), (0.74, 4.6, 0.50), "secondary", (-8, 0, x * 3))

    elif outfit in {"mage", "coat", "ranger"}:
        depth = 7.4 if outfit == "coat" else (6.6 if outfit == "mage" else 5.6)
        for i in range(10):
            x = (i - 4.5) * 0.54
            bone = "SkirtBack" if outfit == "ranger" else ("SkirtTailRight" if x < 0 else "SkirtTailLeft")
            block(bone, (x - 0.28, 15.15 - depth - abs(x) * 0.1, 1.28), (0.60, depth, 0.68),
                  "secondary" if outfit == "ranger" else "primary", (9, 0, x * 3))
        if outfit == "mage":
            block("Body", (-2.4, 21.6, -1.98), (4.8, 1.4, 3.96), "secondary", pattern="stripe")

    elif outfit in {"hoodie", "streetwear"}:
        block("Body", (-2.18, 16.9, -1.96), (4.36, 2.55, 0.44), "secondary")
        for x in (-0.58, 0.38):
            block("Body", (x, 19.7, -1.96), (0.18, 3.38, 0.24), "accent", (0, 0, x * 8))


def build_accessories(block, spec: dict):
    accs = set(spec.get("accessories", []))

    if "cat_ears" in accs:
        block("Head", (1.25, 32.6, -0.7), (1.2, 1.85, 0.9), "hair", (0, 0, 14), mirror=True)
        block("Head", (1.42, 32.85, -0.82), (0.62, 1.15, 0.25), "accent", (0, 0, 14), mirror=True)

    if "fox_ears" in accs:
        block("Head", (1.35, 32.5, -0.6), (1.35, 2.65, 1.05), "hair", (-6, 0, 18), mirror=True)
        block("Head", (1.52, 32.8, -0.74), (0.72, 1.75, 0.26), "secondary", (-6, 0, 18), mirror=True)

    if "rabbit_ears" in accs:
        block("Head", (0.95, 32.7, -0.3), (1.05, 4.4, 0.85), "hair", (-8, 0, 12), mirror=True)
        block("Head", (1.12, 33.1, -0.45), (0.58, 3.4, 0.22), "accent", (-8, 0, 12), mirror=True)

    if "dragon_horns" in accs or "demon_horns" in accs:
        h = 2.8 if "dragon_horns" in accs else 2.1
        block("Head", (1.75, 32.2, -0.8), (0.75, h, 0.75), "accent", (-18, 0, 26), mirror=True)
        block("Head", (2.35, 33.9, -1.1), (0.52, h * 0.72, 0.52), "secondary", (-28, 0, 38), mirror=True)

    if "halo" in accs:
        for i in range(8):
            ang = i * math.pi / 4.0
            hx = math.cos(ang) * 2.1 - 0.35
            hz = math.sin(ang) * 2.1 - 0.35
            block("Head", (hx, 35.1, hz), (0.72, 0.28, 0.72), "accent", pattern="glow")

    if "witch_hat" in accs:
        block("Head", (-4.8, 32.35, -4.8), (9.6, 0.45, 9.6), "primary", (-6, 0, 0))
        block("Head", (-2.6, 32.75, -2.6), (5.2, 2.4, 5.2), "primary", (-10, 0, 0))
        block("Head", (-2.72, 32.82, -2.72), (5.44, 0.62, 5.44), "accent", (-10, 0, 0))
        block("Head", (-1.5, 34.9, -1.2), (3.0, 2.7, 3.0), "primary", (-20, 0, 8))

    if "beret" in accs:
        block("Head", (-3.5, 32.3, -3.2), (7.0, 1.35, 6.8), "accent", (4, 0, 10))
        block("Head", (-0.35, 33.6, -0.2), (0.7, 0.55, 0.7), "accent")

    if "crown" in accs:
        block("Head", (-1.9, 32.7, -1.9), (3.8, 0.7, 3.8), "accent", pattern="glow")
        for x in (-1.6, -0.3, 1.0):
            block("Head", (x, 33.3, -1.95), (0.6, 0.95, 0.45), "accent", pattern="glow")

    if "headphones" in accs:
        block("Head", (-3.55, 29.8, -0.55), (7.1, 3.4, 1.1), "secondary")
        block("Head", (3.05, 26.2, -0.9), (0.85, 2.2, 2.0), "accent", mirror=True)
        block("Head", (3.72, 26.7, -0.45), (0.28, 1.2, 1.1), "accent", mirror=True, pattern="glow")

    if "glasses" in accs:
        block("Head", (0.25, 27.6, -3.45), (2.2, 1.35, 0.16), "accent", mirror=True)
        block("Head", (-0.35, 28.35, -3.46), (0.7, 0.22, 0.18), "accent")

    if "ribbon_bow" in accs:
        block("HairBack", (0.35, 30.8, 2.65), (2.2, 1.1, 0.45), "accent", (0, 0, 16), mirror=True)
        block("HairBack", (-0.45, 30.9, 2.72), (0.9, 0.85, 0.52), "accent")

    if "scarf" in accs:
        block("Body", (-2.6, 22.7, -2.15), (5.2, 1.25, 4.3), "accent")
        block("Body", (0.85, 18.2, -2.28), (1.35, 4.7, 0.48), "accent", (-6, 0, 8))

    if "cape" in accs:
        for i in range(7):
            x = (i - 3) * 0.88
            block("Body", (x - 0.42, 9.2 + abs(x) * 0.25, 2.05 + abs(x) * 0.08),
                  (0.92, 14.2 - abs(x) * 0.25, 0.48), "secondary", (10, 0, x * 2.2))

    if "wings_angel" in accs or "wings_fairy" in accs:
        col = "secondary" if "wings_angel" in accs else "accent"
        pat = "gradient" if "wings_angel" in accs else "glow"
        for i in range(4):
            block("Body", (1.6 + i * 1.15, 20.5 - i * 0.9, 2.15 + i * 0.35),
                  (1.5, 5.4 - i * 0.65, 0.36), col, (14, -18, 22 + i * 8), mirror=True, pattern=pat)

    if "wings_dragon" in accs:
        for i in range(4):
            block("Body", (1.5 + i * 1.35, 20.2 - i * 0.7, 2.1 + i * 0.45),
                  (1.75, 5.6 - i * 0.5, 0.38), "primary", (16, -22, 18 + i * 10), mirror=True)
        block("Body", (1.4, 24.4, 2.1), (5.2, 0.45, 0.45), "accent", (12, -20, 26), mirror=True)

    if "cat_tail" in accs or "fox_tail" in accs or "dragon_tail" in accs:
        is_fox = "fox_tail" in accs
        segs = 6 if not is_fox else 5
        for i in range(segs):
            w = (2.1 - abs(i - 2) * 0.28) if is_fox else (1.15 - i * 0.11)
            col = "hair_tip" if (is_fox and i >= 3) else ("accent" if "dragon_tail" in accs else "hair")
            block("Waist", (-w / 2, 13.8 - i * 0.55 + (i * i * 0.12), 1.85 + i * 1.25),
                  (w, w, 1.55), col, (18 - i * 7, 0, 0))


def write_json(path: Path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def build(spec: dict, pack: Path):
    model = YSMModel("geometry.generated", texture_width=512, texture_height=512, texels_per_unit=3)
    rig(model)
    block = make_sculptor(model, spec["palette"])
    build_head(block, spec)
    build_outfit(block, spec)
    build_accessories(block, spec)
    for d in spec["details"]:
        block(
            d["bone"], d["origin"], d["size"], d["color"],
            rotation=d["rotation"], mirror=d["mirror"], pattern=d["pattern"],
        )
    model.export_main_json(pack / "models/main.json")
    model.export_arm_json(pack / "models/arm.json")
    model.export_texture(pack / "textures/default.png")
    for kind in ("main", "arm"):
        animations = json.loads((ROOT / f"animations/{kind}.animation.json").read_text(encoding="utf8"))
        write_json(pack / f"animations/{kind}.animation.json", animations)

    h_scale = {"standard": 0.94, "slim": 0.96, "chibi": 0.78, "tall": 1.04}[spec["proportions"]]
    w_scale = {"standard": 0.92, "slim": 0.86, "chibi": 0.90, "tall": 0.94}[spec["proportions"]]
    write_json(pack / "ysm.json", {
        "spec": 2,
        "metadata": {
            "name": spec["name"],
            "license": {"type": "CC-BY-4.0"},
            "authors": [{"name": "Lilyco YSM Studio", "role": "AI Procedural Modeling"}],
        },
        "properties": {"height_scale": h_scale, "width_scale": w_scale, "preview_animation": "gui"},
        "files": {
            "player": {
                "model": {"main": "models/main.json", "arm": "models/arm.json"},
                "animation": {"main": "animations/main.animation.json", "arm": "animations/arm.animation.json"},
                "texture": [{"uv": "textures/default.png"}],
            }
        },
    })


def preview(pack: Path):
    scene = BedrockScene(pack / "models/main.json", pack / "textures/default.png")
    views = (0, 35, 90, 180)
    tile_w, tile_h = 200, 340
    sheet = Image.new("RGB", (tile_w * len(views), tile_h))
    for i, yaw in enumerate(views):
        view = render_view(
            scene, width=tile_w, height=tile_h, yaw_deg=yaw, pitch_deg=5,
            target=(0, 16.8, 0), ortho_scale=39, bg_color=(232, 236, 244),
        )
        sheet.paste(view, (i * tile_w, 0))
    out_dir = pack / "renders"
    out_dir.mkdir(exist_ok=True)
    sheet.save(out_dir / "turnaround.png")

    # High-craft head closeup (front + 3/4) for face/eye/hair audit
    head_sheet = Image.new("RGB", (440, 220))
    for i, yaw in enumerate((0, 32)):
        hv = render_view(
            scene, width=220, height=220, yaw_deg=yaw, pitch_deg=3,
            target=(0, 28.5, 0), ortho_scale=15.5, bg_color=(244, 246, 252),
        )
        head_sheet.paste(hv, (i * 220, 0))
    head_sheet.save(out_dir / "head_closeup.png")


def main():
    spec = read_design(sys.stdin.read())
    with TemporaryDirectory(prefix="lilyco-ysm-") as directory:
        pack = Path(directory) / "character"
        build(spec, pack)
        preview(pack)
        archive, _ = package_all(pack, export_bb=False, quiet=True)
        sys.stdout.buffer.write(archive.read_bytes())


if __name__ == "__main__":
    main()
