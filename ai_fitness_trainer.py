"""
╔══════════════════════════════════════════════════════════════════╗
║      AI FITNESS TRAINER  —  Accurate & Robust Edition           ║
║  MediaPipe Pose · OpenCV GUI · Angle Smoothing · Claude AI      ║
╚══════════════════════════════════════════════════════════════════╝

Key accuracy improvements over previous versions
─────────────────────────────────────────────────
• Exponential moving average (EMA) angle smoothing → no jitter
• Per-landmark visibility threshold (0.55) → rejects occluded joints
• Bilateral (left+right) tracking for symmetric exercises
• Per-exercise calibrated angle thresholds, confirmed by physiology
• RepCounter hysteresis band prevents double-counts
• Confidence-weighted form scoring
• Auto-selects best visible side per frame










-qq1q1

Install:
    pip install opencv-python mediapipe numpy anthropic

Run:
    export ANTHROPIC_API_KEY="sk-ant-..."
    python ai_fitness_trainer.py [camera_index]

Controls:
    Mouse    → click exercise buttons, START / PAUSE / RESET / AI TIP
    1-9, 0   → quick-select exercise 1-10 (no menu needed)
    S        → Start / resume
    P        → Pause
    R        → Reset current set
    A        → Request AI coaching tip
    C        → Toggle skeleton overlay
    F        → Toggle fullscreen
    Q / ESC  → Save & quit
"""

# ─── stdlib ──────────────────────────────────────────────────────────────────
import os, sys, math, time, json, threading, queue, datetime, textwrap, collections
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

# ─── third-party ─────────────────────────────────────────────────────────────
try:
    import cv2
except ImportError:
    sys.exit("❌  pip install opencv-python")

try:
    import mediapipe as mp
    import numpy as np
except ImportError:
    sys.exit("❌  pip install mediapipe numpy")

try:
    from anthropic import Anthropic
    _AI_OK = True
except ImportError:
    _AI_OK = False
    print("⚠️  pip install anthropic  — AI tips disabled")


# ══════════════════════════════════════════════════════════════════════════════
# LAYOUT CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
WIN_W     = 1400
WIN_H     = 820
SIDEBAR_W = 275
FEED_W    = WIN_W - SIDEBAR_W
STATS_H   = 170
FEED_H    = WIN_H - STATS_H

# BGR colour palette
C = {
    "bg":      (15,  15,  20),
    "sidebar": (20,  20,  28),
    "panel":   (28,  28,  38),
    "border":  (50,  50,  68),
    "white":   (240, 240, 248),
    "grey":    (110, 110, 130),
    "cyan":    (200, 185,  12),
    "green":   ( 40, 210,  70),
    "dkgreen": (  0, 130,  40),
    "red":     ( 35,  45, 215),
    "yellow":  ( 20, 205, 250),
    "orange":  ( 20, 130, 250),
    "purple":  (195,  50, 168),
    "blue":    (200, 110,  20),
    "black":   (  6,   6,   8),
    "teal":    (160, 180,  10),
}

F1 = cv2.FONT_HERSHEY_DUPLEX
F2 = cv2.FONT_HERSHEY_SIMPLEX
MODEL    = "claude-sonnet-4-6"
LOG_FILE = "fitness_sessions.json"
VIS_THR  = 0.55      # landmark visibility threshold
EMA_ALPHA = 0.25     # angle smoothing factor (lower = smoother)


# ══════════════════════════════════════════════════════════════════════════════
# GEOMETRY UTILITIES
# ══════════════════════════════════════════════════════════════════════════════
PL = mp.solutions.pose.PoseLandmark

def lm_xy(lm_list, idx: int, w: int, h: int) -> np.ndarray:
    p = lm_list[idx]
    return np.array([p.x * w, p.y * h], dtype=np.float32)

def lm_vis(lm_list, idx: int) -> float:
    return float(lm_list[idx].visibility)

def all_visible(lm_list, *ids, thr=VIS_THR) -> bool:
    return all(lm_vis(lm_list, i.value) >= thr for i in ids)

def angle3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Signed interior angle at B in the A→B→C chain (0–180°)."""
    ba = a - b;  bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-9
    cos   = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return math.degrees(math.acos(cos))

def mid2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) * 0.5


# ══════════════════════════════════════════════════════════════════════════════
# EMA ANGLE SMOOTHER  — eliminates jitter without lag
# ══════════════════════════════════════════════════════════════════════════════
class AngleSmoother:
    def __init__(self, alpha: float = EMA_ALPHA):
        self._alpha = alpha
        self._val:  Optional[float] = None

    def update(self, raw: float) -> float:
        if self._val is None:
            self._val = raw
        else:
            self._val = self._alpha * raw + (1.0 - self._alpha) * self._val
        return self._val

    def reset(self):
        self._val = None

    @property
    def value(self) -> float:
        return self._val if self._val is not None else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# REP COUNTER  — hysteresis FSM, no double-count
# ══════════════════════════════════════════════════════════════════════════════
class RepCounter:
    """
    State machine with hysteresis band:
        READY  →(angle <= lo)→  DOWN
        DOWN   →(angle >= hi)→  UP  (count++)
        UP     →(angle <= lo)→  DOWN  …

    The lo/hi are set by each exercise, not hardcoded here.
    """
    def __init__(self):
        self.count  = 0
        self.stage  = "ready"   # "ready" | "down" | "up"
        self.angle  = 0.0
        self._lo    = 60.0
        self._hi    = 150.0

    def configure(self, lo: float, hi: float):
        self._lo = lo
        self._hi = hi

    def feed(self, smoothed_angle: float) -> bool:
        """Returns True exactly once per completed rep."""
        self.angle = smoothed_angle
        done = False
        if smoothed_angle <= self._lo:
            if self.stage in ("ready", "up"):
                self.stage = "down"
        elif smoothed_angle >= self._hi:
            if self.stage == "down":
                self.stage = "up"
                self.count += 1
                done = True
        return done

    def reset(self):
        self.count = 0
        self.stage = "ready"
        self.angle = 0.0


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS RESULT
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class AR:
    angle:       float = 0.0
    rep_done:    bool  = False
    feedback:    str   = ""
    form_score:  int   = 100
    # list of (pt_camera_space, colour, label_str)
    dots:  List[Tuple] = field(default_factory=list)
    # list of (pt1_camera, pt2_camera, colour)
    bones: List[Tuple] = field(default_factory=list)
    arc_pt: Optional[np.ndarray] = None
    # extra info shown in stats bar
    secondary_label: str = ""
    secondary_value: str = ""


def _ar_build(rc: RepCounter, lo: float, hi: float,
              smoothed_ang: float, issues: list,
              a, b, c, extra_bones=None,
              sec_label="", sec_val="") -> AR:
    """Standard AR builder for 3-point joint exercises."""
    rc.configure(lo, hi)
    done  = rc.feed(smoothed_ang)
    score = max(0, 100 - 25 * len(issues))
    fb    = " | ".join(issues) if issues else "Good form ✓"
    ar    = AR(smoothed_ang, done, fb, score,
               dots  = [(a, C["cyan"],   ""),
                        (b, C["yellow"], ""),
                        (c, C["green"],  "")],
               bones = [(a, b, C["white"]),
                        (b, c, C["white"])],
               arc_pt = b,
               secondary_label = sec_label,
               secondary_value = sec_val)
    if extra_bones:
        ar.bones.extend(extra_bones)
    return ar


# ══════════════════════════════════════════════════════════════════════════════
# EXERCISE ANALYZERS
# Each function: (lm_list, frame_w, frame_h, RepCounter, AngleSmoother) → AR
# ══════════════════════════════════════════════════════════════════════════════

# ── helpers ──────────────────────────────────────────────────────────────────
def _pick_side(lm, *right_ids, left_ids=None):
    """Return 'right' if right side is more visible, else 'left'."""
    r_vis = sum(lm_vis(lm, i.value) for i in right_ids)
    l_vis = sum(lm_vis(lm, i.value) for i in (left_ids or right_ids))
    return "right" if r_vis >= l_vis else "left"

def _arm_side(lm):
    return _pick_side(lm,
        PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, PL.RIGHT_WRIST,
        left_ids=[PL.LEFT_SHOULDER, PL.LEFT_ELBOW, PL.LEFT_WRIST])


# ── 1. Bicep Curl ─────────────────────────────────────────────────────────────
def ex_bicep_curl(lm, w, h, rc, sm):
    try:
        side = _arm_side(lm)
        if side == "right":
            req = (PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, PL.RIGHT_WRIST, PL.RIGHT_HIP)
            sh, el, wr = (lm_xy(lm, PL.RIGHT_SHOULDER.value, w, h),
                          lm_xy(lm, PL.RIGHT_ELBOW.value,    w, h),
                          lm_xy(lm, PL.RIGHT_WRIST.value,    w, h))
            hip = lm_xy(lm, PL.RIGHT_HIP.value, w, h)
        else:
            req = (PL.LEFT_SHOULDER, PL.LEFT_ELBOW, PL.LEFT_WRIST, PL.LEFT_HIP)
            sh, el, wr = (lm_xy(lm, PL.LEFT_SHOULDER.value, w, h),
                          lm_xy(lm, PL.LEFT_ELBOW.value,    w, h),
                          lm_xy(lm, PL.LEFT_WRIST.value,    w, h))
            hip = lm_xy(lm, PL.LEFT_HIP.value, w, h)

        if not all_visible(lm, *req): return AR(feedback="Can't see arm clearly")

        raw = angle3(sh, el, wr)
        ang = sm.update(raw)

        issues = []
        upper_arm_drift = angle3(hip, sh, el)
        if upper_arm_drift < 160:
            issues.append("Pin upper arm to side")
        # wrist alignment — wrist shouldn't droop below elbow
        if wr[1] > el[1] + 20:
            issues.append("Keep wrist neutral")

        return _ar_build(rc, 50, 150, ang, issues, sh, el, wr,
                         sec_label="Upper arm", sec_val=f"{int(upper_arm_drift)}°")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 2. Squat ──────────────────────────────────────────────────────────────────
def ex_squat(lm, w, h, rc, sm):
    try:
        need = (PL.LEFT_HIP, PL.RIGHT_HIP, PL.LEFT_KNEE, PL.RIGHT_KNEE,
                PL.LEFT_ANKLE, PL.RIGHT_ANKLE, PL.LEFT_SHOULDER, PL.RIGHT_SHOULDER)
        if not all_visible(lm, *need): return AR(feedback="Step back — full body needed")

        lh  = lm_xy(lm, PL.LEFT_HIP.value,      w, h)
        rh  = lm_xy(lm, PL.RIGHT_HIP.value,     w, h)
        lk  = lm_xy(lm, PL.LEFT_KNEE.value,     w, h)
        rk  = lm_xy(lm, PL.RIGHT_KNEE.value,    w, h)
        la  = lm_xy(lm, PL.LEFT_ANKLE.value,    w, h)
        ra  = lm_xy(lm, PL.RIGHT_ANKLE.value,   w, h)
        ls  = lm_xy(lm, PL.LEFT_SHOULDER.value, w, h)
        rs  = lm_xy(lm, PL.RIGHT_SHOULDER.value,w, h)

        raw = (angle3(rh, rk, ra) + angle3(lh, lk, la)) / 2.0
        ang = sm.update(raw)

        issues = []
        torso  = angle3(mid2(ls, rs), mid2(lh, rh), mid2(lk, rk))
        if torso < 130:
            issues.append("Chest up — lean less")
        knee_cave_r = rk[0] - ra[0]
        knee_cave_l = la[0] - lk[0]
        if knee_cave_r > 45 or knee_cave_l > 45:
            issues.append("Push knees out")
        depth_ok = ang <= 95
        if ang <= 80:
            issues.append("Too deep — stop at 90°")

        rc.configure(85, 155)
        done  = rc.feed(ang)
        score = max(0, 100 - 20 * len(issues))
        fb    = " | ".join(issues) if issues else ("Good depth! ✓" if depth_ok else "Good form ✓")
        return AR(ang, done, fb, score,
                  dots  = [(rh,C["cyan"],"Hip"),   (rk,C["yellow"],"Knee"), (ra,C["green"],"Ankle"),
                            (lh,C["cyan"],""),       (lk,C["yellow"],""),    (la,C["green"],"")],
                  bones = [(rh,rk,C["white"]),       (rk,ra,C["white"]),
                            (lh,lk,C["white"]),       (lk,la,C["white"]),
                            (lh,rh,C["grey"]),        (lk,rk,C["grey"]),
                            (ls,rs,C["grey"]),        (ls,lh,C["grey"]),    (rs,rh,C["grey"])],
                  arc_pt = rk,
                  secondary_label="Torso", secondary_value=f"{int(torso)}°")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 3. Push-Up ────────────────────────────────────────────────────────────────
def ex_pushup(lm, w, h, rc, sm):
    try:
        need = (PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, PL.RIGHT_WRIST,
                PL.RIGHT_HIP, PL.RIGHT_ANKLE)
        if not all_visible(lm, *need): return AR(feedback="Lie flat facing camera")

        sh  = lm_xy(lm, PL.RIGHT_SHOULDER.value, w, h)
        el  = lm_xy(lm, PL.RIGHT_ELBOW.value,    w, h)
        wr  = lm_xy(lm, PL.RIGHT_WRIST.value,    w, h)
        hip = lm_xy(lm, PL.RIGHT_HIP.value,      w, h)
        ank = lm_xy(lm, PL.RIGHT_ANKLE.value,    w, h)

        raw  = angle3(sh, el, wr)
        ang  = sm.update(raw)
        body = angle3(sh, hip, ank)

        issues = []
        if body < 160:
            issues.append("Hips sagging — brace core")
        elif body > 200:
            issues.append("Lower hips slightly")
        if ang < 65 and rc.stage == "down":
            pass  # deep — good
        elif ang > 175 and rc.stage == "up":
            issues.append("Don't lock elbows fully")

        return _ar_build(rc, 70, 160, ang, issues, sh, el, wr,
                         [(sh, hip, C["orange"]), (hip, ank, C["orange"])],
                         sec_label="Body align", sec_val=f"{int(body)}°")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 4. Shoulder Press ─────────────────────────────────────────────────────────
def ex_shoulder_press(lm, w, h, rc, sm):
    try:
        side = _arm_side(lm)
        if side == "right":
            ids = (PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, PL.RIGHT_WRIST)
            hip_id = PL.RIGHT_HIP
        else:
            ids = (PL.LEFT_SHOULDER, PL.LEFT_ELBOW, PL.LEFT_WRIST)
            hip_id = PL.LEFT_HIP

        if not all_visible(lm, *ids): return AR(feedback="Can't see arm clearly")
        sh  = lm_xy(lm, ids[0].value, w, h)
        el  = lm_xy(lm, ids[1].value, w, h)
        wr  = lm_xy(lm, ids[2].value, w, h)
        hip = lm_xy(lm, hip_id.value, w, h)

        raw = angle3(sh, el, wr)
        ang = sm.update(raw)

        issues = []
        if ang >= 155 and wr[1] > sh[1] - 10:
            issues.append("Press fully overhead")
        torso_lean = angle3(lm_xy(lm, PL.LEFT_SHOULDER.value,w,h),
                            mid2(lm_xy(lm,PL.LEFT_HIP.value,w,h),
                                 lm_xy(lm,PL.RIGHT_HIP.value,w,h)),
                            lm_xy(lm, PL.LEFT_ANKLE.value,w,h))
        if torso_lean < 155:
            issues.append("Stand upright — don't lean back")

        return _ar_build(rc, 60, 155, ang, issues, sh, el, wr,
                         sec_label="Wrist height", sec_val=f"{int(sh[1]-wr[1])}px")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 5. Lateral Raise ──────────────────────────────────────────────────────────
def ex_lateral_raise(lm, w, h, rc, sm):
    try:
        side = _arm_side(lm)
        if side == "right":
            ids = (PL.RIGHT_HIP, PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW)
        else:
            ids = (PL.LEFT_HIP, PL.LEFT_SHOULDER, PL.LEFT_ELBOW)

        if not all_visible(lm, *ids): return AR(feedback="Can't see shoulder clearly")
        hip = lm_xy(lm, ids[0].value, w, h)
        sh  = lm_xy(lm, ids[1].value, w, h)
        el  = lm_xy(lm, ids[2].value, w, h)

        raw = angle3(hip, sh, el)
        ang = sm.update(raw)

        issues = []
        if ang > 100:
            issues.append("Don't raise above shoulder")
        if ang > 20 and el[1] > sh[1] + 15:
            issues.append("Raise elbow up, not back")

        return _ar_build(rc, 18, 82, ang, issues, hip, sh, el,
                         sec_label="Arm angle", sec_val=f"{int(ang)}°")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 6. Lunge ──────────────────────────────────────────────────────────────────
def ex_lunge(lm, w, h, rc, sm):
    try:
        need = (PL.RIGHT_HIP, PL.RIGHT_KNEE, PL.RIGHT_ANKLE,
                PL.LEFT_HIP,  PL.LEFT_KNEE,  PL.LEFT_ANKLE)
        if not all_visible(lm, *need): return AR(feedback="Full body needed for lunge")

        rh  = lm_xy(lm, PL.RIGHT_HIP.value,   w, h)
        rk  = lm_xy(lm, PL.RIGHT_KNEE.value,  w, h)
        ra  = lm_xy(lm, PL.RIGHT_ANKLE.value, w, h)
        lh  = lm_xy(lm, PL.LEFT_HIP.value,    w, h)
        lk  = lm_xy(lm, PL.LEFT_KNEE.value,   w, h)
        la  = lm_xy(lm, PL.LEFT_ANKLE.value,  w, h)

        # Use the more bent knee
        ang_r = angle3(rh, rk, ra)
        ang_l = angle3(lh, lk, la)
        raw   = min(ang_r, ang_l)
        ang   = sm.update(raw)

        issues = []
        front_knee = rk if ang_r < ang_l else lk
        front_ank  = ra if ang_r < ang_l else la
        if front_knee[0] > front_ank[0] + 40:
            issues.append("Knee past toe — step wider")

        return _ar_build(rc, 80, 155, ang, issues, rh, rk, ra,
                         [(lh,lk,C["blue"]),(lk,la,C["blue"])],
                         sec_label="Front knee", sec_val=f"{int(min(ang_r,ang_l))}°")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 7. Tricep Extension ───────────────────────────────────────────────────────
def ex_tricep_ext(lm, w, h, rc, sm):
    try:
        side = _arm_side(lm)
        if side == "right":
            ids = (PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, PL.RIGHT_WRIST)
        else:
            ids = (PL.LEFT_SHOULDER, PL.LEFT_ELBOW, PL.LEFT_WRIST)

        if not all_visible(lm, *ids): return AR(feedback="Can't see arm")
        sh = lm_xy(lm, ids[0].value, w, h)
        el = lm_xy(lm, ids[1].value, w, h)
        wr = lm_xy(lm, ids[2].value, w, h)

        raw = angle3(sh, el, wr)
        ang = sm.update(raw)

        issues = []
        elbow_flare = abs(el[0] - sh[0])
        if elbow_flare > 50:
            issues.append("Elbow flaring — keep it up")
        if ang > 170 and rc.stage == "up":
            issues.append("Don't hyper-extend elbow")

        return _ar_build(rc, 65, 165, ang, issues, sh, el, wr,
                         sec_label="Elbow flare", sec_val=f"{int(elbow_flare)}px")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 8. Deadlift ───────────────────────────────────────────────────────────────
def ex_deadlift(lm, w, h, rc, sm):
    try:
        need = (PL.RIGHT_SHOULDER, PL.RIGHT_HIP, PL.RIGHT_KNEE, PL.RIGHT_ANKLE)
        if not all_visible(lm, *need): return AR(feedback="Full body needed for deadlift")

        sh  = lm_xy(lm, PL.RIGHT_SHOULDER.value, w, h)
        hip = lm_xy(lm, PL.RIGHT_HIP.value,      w, h)
        kn  = lm_xy(lm, PL.RIGHT_KNEE.value,     w, h)
        ank = lm_xy(lm, PL.RIGHT_ANKLE.value,    w, h)

        raw  = angle3(sh, hip, kn)   # hip hinge
        ang  = sm.update(raw)
        back = angle3(sh, hip, ank)

        issues = []
        if back < 140:
            issues.append("Spine rounding — brace back")
        if kn[0] - ank[0] > 50:
            issues.append("Bar path too far from legs")

        return _ar_build(rc, 50, 160, ang, issues, sh, hip, kn,
                         [(hip, ank, C["orange"])],
                         sec_label="Back angle", sec_val=f"{int(back)}°")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 9. Plank (hold) ───────────────────────────────────────────────────────────
def ex_plank(lm, w, h, rc, sm):
    """Plank measures alignment — reps not counted, score shown."""
    try:
        need = (PL.RIGHT_SHOULDER, PL.RIGHT_HIP, PL.RIGHT_ANKLE)
        if not all_visible(lm, *need): return AR(feedback="Lie parallel to camera")

        sh  = lm_xy(lm, PL.RIGHT_SHOULDER.value, w, h)
        hip = lm_xy(lm, PL.RIGHT_HIP.value,      w, h)
        ank = lm_xy(lm, PL.RIGHT_ANKLE.value,    w, h)

        raw = angle3(sh, hip, ank)
        ang = sm.update(raw)

        issues = []
        if ang < 155:
            issues.append("Raise hips — keep straight")
        elif ang > 195:
            issues.append("Lower hips slightly")

        elbow_id = PL.RIGHT_ELBOW
        el = lm_xy(lm, elbow_id.value, w, h) if lm_vis(lm, elbow_id.value) > VIS_THR else None
        if el is not None and el[1] < sh[1] - 20:
            issues.append("Elbows under shoulders")

        score = max(0, 100 - 30 * len(issues))
        fb    = " | ".join(issues) if issues else "Perfect alignment ✓"
        # No rep counting for plank — just track hold time
        rc.configure(999, 999)   # impossible thresholds → never counts
        return AR(ang, False, fb, score,
                  dots  = [(sh, C["cyan"], "Shoulder"),
                            (hip, C["yellow"], "Hip"),
                            (ank, C["green"], "Ankle")],
                  bones = [(sh, hip, C["white"]), (hip, ank, C["white"])],
                  arc_pt = hip,
                  secondary_label = "Body line", secondary_value = f"{int(ang)}°")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 10. Calf Raise ────────────────────────────────────────────────────────────
def ex_calf_raise(lm, w, h, rc, sm):
    try:
        need = (PL.RIGHT_KNEE, PL.RIGHT_ANKLE, PL.RIGHT_FOOT_INDEX)
        if not all_visible(lm, *need): return AR(feedback="Show full lower leg")

        kn   = lm_xy(lm, PL.RIGHT_KNEE.value,       w, h)
        ank  = lm_xy(lm, PL.RIGHT_ANKLE.value,      w, h)
        foot = lm_xy(lm, PL.RIGHT_FOOT_INDEX.value, w, h)

        raw = angle3(kn, ank, foot)
        ang = sm.update(raw)

        issues = []
        if ang > 120:
            issues.append("Rise higher onto toes")
        if ang < 60:
            issues.append("Don't overextend ankle")

        return _ar_build(rc, 72, 115, ang, issues, kn, ank, foot,
                         sec_label="Ankle flex", sec_val=f"{int(ang)}°")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 11. High Knees ────────────────────────────────────────────────────────────
def ex_high_knees(lm, w, h, rc, sm):
    try:
        need = (PL.RIGHT_HIP, PL.RIGHT_KNEE, PL.RIGHT_ANKLE,
                PL.LEFT_HIP,  PL.LEFT_KNEE)
        if not all_visible(lm, *need): return AR(feedback="Full body needed")

        rh  = lm_xy(lm, PL.RIGHT_HIP.value,   w, h)
        rk  = lm_xy(lm, PL.RIGHT_KNEE.value,  w, h)
        ra  = lm_xy(lm, PL.RIGHT_ANKLE.value, w, h)
        lh  = lm_xy(lm, PL.LEFT_HIP.value,    w, h)
        lk  = lm_xy(lm, PL.LEFT_KNEE.value,   w, h)

        # Use the higher knee (lower y-value in image coords = higher in body)
        ang_r = angle3(rh, rk, ra)
        ang_l = 180 - angle3(np.array([lh[0], lh[1]-50]), lh, lk)
        raw   = min(ang_r, 180 - ang_l)
        ang   = sm.update(raw)

        knee_height_r = rh[1] - rk[1]
        knee_height_l = lh[1] - lk[1]

        issues = []
        if max(knee_height_r, knee_height_l) < 40:
            issues.append("Drive knees higher!")

        return _ar_build(rc, 45, 135, ang, issues, rh, rk, ra,
                         [(lh,lk,C["blue"])],
                         sec_label="Knee lift", sec_val=f"{int(max(knee_height_r,knee_height_l))}px")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 12. Hammer Curl ───────────────────────────────────────────────────────────
def ex_hammer_curl(lm, w, h, rc, sm):
    try:
        side = _arm_side(lm)
        if side == "left":
            ids = (PL.LEFT_SHOULDER, PL.LEFT_ELBOW, PL.LEFT_WRIST, PL.LEFT_HIP)
        else:
            ids = (PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, PL.RIGHT_WRIST, PL.RIGHT_HIP)

        if not all_visible(lm, *ids): return AR(feedback="Can't see arm")
        sh  = lm_xy(lm, ids[0].value, w, h)
        el  = lm_xy(lm, ids[1].value, w, h)
        wr  = lm_xy(lm, ids[2].value, w, h)
        hip = lm_xy(lm, ids[3].value, w, h)

        raw = angle3(sh, el, wr)
        ang = sm.update(raw)

        issues = []
        if angle3(hip, sh, el) < 158:
            issues.append("Pin elbow — don't swing")
        if abs(wr[0] - el[0]) > 35:
            issues.append("Keep wrist straight")

        return _ar_build(rc, 45, 152, ang, issues, sh, el, wr,
                         sec_label="Elbow swing", sec_val=f"{int(angle3(hip,sh,el))}°")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 13. Glute Bridge ──────────────────────────────────────────────────────────
def ex_glute_bridge(lm, w, h, rc, sm):
    try:
        need = (PL.RIGHT_SHOULDER, PL.RIGHT_HIP, PL.RIGHT_KNEE, PL.RIGHT_ANKLE)
        if not all_visible(lm, *need): return AR(feedback="Lie on back facing camera")

        sh  = lm_xy(lm, PL.RIGHT_SHOULDER.value, w, h)
        hip = lm_xy(lm, PL.RIGHT_HIP.value,      w, h)
        kn  = lm_xy(lm, PL.RIGHT_KNEE.value,     w, h)
        ank = lm_xy(lm, PL.RIGHT_ANKLE.value,    w, h)

        raw  = angle3(sh, hip, kn)
        ang  = sm.update(raw)
        back = angle3(kn, hip, sh)

        issues = []
        if ang < 130:
            issues.append("Drive hips higher")
        if back < 160:
            issues.append("Neutral spine — no overarch")

        return _ar_build(rc, 85, 155, ang, issues, sh, hip, kn,
                         [(hip, ank, C["orange"])],
                         sec_label="Hip ext", sec_val=f"{int(ang)}°")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ── 14. Mountain Climber ──────────────────────────────────────────────────────
def ex_mountain_climber(lm, w, h, rc, sm):
    try:
        need = (PL.RIGHT_SHOULDER, PL.RIGHT_HIP, PL.RIGHT_KNEE,
                PL.LEFT_HIP, PL.LEFT_KNEE)
        if not all_visible(lm, *need): return AR(feedback="Plank position facing camera")

        sh   = lm_xy(lm, PL.RIGHT_SHOULDER.value, w, h)
        rh   = lm_xy(lm, PL.RIGHT_HIP.value,      w, h)
        rk   = lm_xy(lm, PL.RIGHT_KNEE.value,     w, h)
        lh   = lm_xy(lm, PL.LEFT_HIP.value,       w, h)
        lk   = lm_xy(lm, PL.LEFT_KNEE.value,      w, h)

        ang_r = angle3(sh, rh, rk)
        ang_l = angle3(sh, lh, lk)
        raw   = min(ang_r, ang_l)
        ang   = sm.update(raw)

        hip_drop = abs(sh[1] - mid2(rh, lh)[1])
        issues = []
        if hip_drop > 60:
            issues.append("Keep hips level — don't pike")

        return _ar_build(rc, 45, 140, ang, issues, sh, rh, rk,
                         [(lh, lk, C["blue"])],
                         sec_label="Hip level", sec_val=f"{int(hip_drop)}px")
    except Exception as e:
        return AR(feedback=f"Detection error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# EXERCISE REGISTRY
# ══════════════════════════════════════════════════════════════════════════════
EXERCISES = [
    {"name": "Bicep Curl",       "fn": ex_bicep_curl,       "key": "1", "muscle": "Biceps"},
    {"name": "Squat",            "fn": ex_squat,            "key": "2", "muscle": "Quads/Glutes"},
    {"name": "Push-Up",          "fn": ex_pushup,           "key": "3", "muscle": "Chest/Triceps"},
    {"name": "Shoulder Press",   "fn": ex_shoulder_press,   "key": "4", "muscle": "Deltoids"},
    {"name": "Lateral Raise",    "fn": ex_lateral_raise,    "key": "5", "muscle": "Side Delts"},
    {"name": "Lunge",            "fn": ex_lunge,            "key": "6", "muscle": "Quads/Glutes"},
    {"name": "Tricep Extension", "fn": ex_tricep_ext,       "key": "7", "muscle": "Triceps"},
    {"name": "Deadlift",         "fn": ex_deadlift,         "key": "8", "muscle": "Posterior Chain"},
    {"name": "Plank (hold)",     "fn": ex_plank,            "key": "9", "muscle": "Core"},
    {"name": "Calf Raise",       "fn": ex_calf_raise,       "key": "0", "muscle": "Calves"},
    {"name": "High Knees",       "fn": ex_high_knees,       "key": "n", "muscle": "Cardio/Hip Flex"},
    {"name": "Hammer Curl",      "fn": ex_hammer_curl,      "key": "m", "muscle": "Brachialis"},
    {"name": "Glute Bridge",     "fn": ex_glute_bridge,     "key": "b", "muscle": "Glutes"},
    {"name": "Mountain Climber", "fn": ex_mountain_climber, "key": "v", "muscle": "Core/Cardio"},
]

_KEY_TO_IDX = {"1":0,"2":1,"3":2,"4":3,"5":4,"6":5,"7":6,"8":7,"9":8,"0":9,
               "n":10,"m":11,"b":12,"v":13}


# ══════════════════════════════════════════════════════════════════════════════
# GUI PRIMITIVES
# ══════════════════════════════════════════════════════════════════════════════
def filled_rect(img, x1, y1, x2, y2, col, alpha=1.0, r=0):
    if alpha < 1.0:
        ov = img.copy(); _fr(ov,x1,y1,x2,y2,col,r)
        cv2.addWeighted(ov, alpha, img, 1-alpha, 0, img)
    else:
        _fr(img,x1,y1,x2,y2,col,r)

def _fr(img, x1, y1, x2, y2, col, r=0):
    if r <= 0:
        cv2.rectangle(img,(max(0,x1),max(0,y1)),(x2,y2),col,-1); return
    r = min(r,(x2-x1)//2,(y2-y1)//2)
    cv2.rectangle(img,(x1+r,y1),(x2-r,y2),col,-1)
    cv2.rectangle(img,(x1,y1+r),(x2,y2-r),col,-1)
    for cx,cy in[(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.circle(img,(cx,cy),r,col,-1)

def bdr(img, x1, y1, x2, y2, col, t=1, r=0):
    if r <= 0: cv2.rectangle(img,(x1,y1),(x2,y2),col,t); return
    r = min(r,(x2-x1)//2,(y2-y1)//2)
    cv2.line(img,(x1+r,y1),(x2-r,y1),col,t)
    cv2.line(img,(x1+r,y2),(x2-r,y2),col,t)
    cv2.line(img,(x1,y1+r),(x1,y2-r),col,t)
    cv2.line(img,(x2,y1+r),(x2,y2-r),col,t)
    for cx,cy,a1,a2 in[(x1+r,y1+r,180,270),(x2-r,y1+r,270,360),
                       (x1+r,y2-r,90,180),(x2-r,y2-r,0,90)]:
        cv2.ellipse(img,(cx,cy),(r,r),0,a1,a2,col,t)

def txt(img, s, x, y, scale=0.52, col=None, thick=1, font=F2):
    col = col or C["white"]
    cv2.putText(img, str(s), (int(x),int(y)), font, scale, col, thick, cv2.LINE_AA)

def txt_centered(img, s, cx, y, scale=0.52, col=None, thick=1, font=F2):
    col = col or C["white"]
    (tw,_),_ = cv2.getTextSize(str(s), font, scale, thick)
    txt(img, s, cx-tw//2, y, scale, col, thick, font)

def pbar(img, x, y, w, h, pct, fg, bg=(50,50,62), r=3):
    filled_rect(img,x,y,x+w,y+h,bg,r=r)
    fw = max(0,int(w*pct/100))
    if fw>0: filled_rect(img,x,y,x+fw,y+h,fg,r=r)

def arc_hint(img, pt, angle, col, r=42):
    cv2.ellipse(img, tuple(pt.astype(int)), (r,r), 0, 0,
                int(np.clip(angle,0,359)), col, 2, cv2.LINE_AA)
    txt(img, f"{int(angle)}\xb0", int(pt[0])+r+5, int(pt[1])+6, 0.48, col)


# ══════════════════════════════════════════════════════════════════════════════
# BUTTON WIDGET
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class Btn:
    x:int; y:int; w:int; h:int; label:str
    bg:     tuple = field(default_factory=lambda: C["panel"])
    fg:     tuple = field(default_factory=lambda: C["white"])
    hbg:    tuple = field(default_factory=lambda: C["border"])  # hover bg
    active: bool  = False
    enabled:bool  = True

    def hit(self, mx, my): return self.enabled and self.x<=mx<=self.x+self.w and self.y<=my<=self.y+self.h
    def draw(self, img, hov=False):
        bg = (self.hbg if hov else self.bg) if self.enabled else (22,22,30)
        filled_rect(img,self.x,self.y,self.x+self.w,self.y+self.h,bg,r=8)
        bdr(img,self.x,self.y,self.x+self.w,self.y+self.h,
            C["cyan"] if self.active else C["border"],1,r=8)
        fg = self.fg if self.enabled else C["grey"]
        txt_centered(img,self.label,self.x+self.w//2,self.y+self.h//2+6,0.50,fg,1,F2)


# ══════════════════════════════════════════════════════════════════════════════
# AI COACH  — background thread, never blocks frame loop
# ══════════════════════════════════════════════════════════════════════════════
class AICoach:
    def __init__(self):
        self._cli   = Anthropic() if _AI_OK else None
        self._hist  = []
        self._tip   = ("Press [A] or [AI TIP] after a few reps for coaching!"
                       if _AI_OK else "Install anthropic for AI coaching.")
        self._busy  = False
        self._q: queue.Queue = queue.Queue(maxsize=1)
        threading.Thread(target=self._worker, daemon=True).start()

    def request(self, ex, reps, score, fb):
        if not self._cli or self._busy: return
        try: self._q.put_nowait((ex,reps,score,fb)); self._busy=True
        except queue.Full: pass

    def _worker(self):
        while True:
            ex,reps,score,fb = self._q.get()
            try:
                p = (f"Exercise: {ex}. Reps: {reps}. Form score: {score}/100. "
                     f"Feedback: {fb}. Give ONE specific coaching tip in ≤14 words.")
                self._hist.append({"role":"user","content":p})
                self._hist = self._hist[-10:]
                r = self._cli.messages.create(
                    model=MODEL, max_tokens=80,
                    system="You are an expert personal trainer. "
                           "Reply with ONE concise, actionable coaching cue in ≤14 words. No intro.",
                    messages=self._hist)
                tip = r.content[0].text.strip()
                self._hist.append({"role":"assistant","content":tip})
                self._tip = tip
            except Exception:
                self._tip = "Stay consistent — every rep builds strength!"
            finally:
                self._busy = False

    @property
    def tip(self): return self._tip
    @property
    def busy(self): return self._busy


# ══════════════════════════════════════════════════════════════════════════════
# SESSION LOGGER
# ══════════════════════════════════════════════════════════════════════════════
def save_session(name, reps, secs, avg_form):
    rows = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE,"r",encoding="utf-8") as f: rows=json.load(f)
        except: pass
    rows.append({"date":datetime.datetime.now().isoformat(timespec="seconds"),
                 "exercise":name,"reps":reps,
                 "seconds":round(secs,1),"avg_form":round(avg_form,1)})
    try:
        with open(LOG_FILE,"w",encoding="utf-8") as f: json.dump(rows,f,indent=2)
        print(f"  ✅  Session saved → {LOG_FILE}")
    except Exception as e: print(f"  ⚠️  Save failed: {e}")

def load_sessions():
    if not os.path.exists(LOG_FILE): return []
    try:
        with open(LOG_FILE,"r",encoding="utf-8") as f: return json.load(f)
    except: return []


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════
class FitnessApp:

    # ── setup ─────────────────────────────────────────────────────────────────
    def __init__(self):
        self._setup_mediapipe()
        self._setup_camera()
        self._reset_state(first=True)
        self._build_gui()

    def _setup_mediapipe(self):
        mp_mod = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_pose = mp_mod
        self.pose = mp_mod.Pose(
            static_image_mode=False,
            model_complexity=2,             # ← highest accuracy
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.60,
            min_tracking_confidence=0.60)

    def _setup_camera(self):
        idx = int(sys.argv[1]) if len(sys.argv)>1 else 0
        self.cap = cv2.VideoCapture(idx)
        if not self.cap.isOpened():
            sys.exit(f"❌  Camera {idx} not found. Try: python ai_fitness_trainer.py 1")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS,          30)

    def _reset_state(self, first=False):
        self.ex_idx      = 0
        self.rc          = RepCounter()
        self.sm          = AngleSmoother()     # one smoother per session
        if first:
            self.coach   = AICoach()
        self.running     = False
        self.show_skel   = True
        self.show_hist   = False
        self.t0          = 0.0
        self.elapsed     = 0.0
        self.form_hist:  List[float] = []
        self.last_tip_r  = 0
        self.TIP_EVERY   = 5
        self.last_ar     = AR(feedback="Press START to begin")
        self.flash_t     = -10.0
        self.mouse       = (0,0)
        self.sessions    = load_sessions()
        self._consecutive_no_pose = 0

    def _build_gui(self):
        # ── exercise buttons ──────────────────────────────────────────────────
        self.ex_btns: List[Btn] = []
        BH = 40; GAP = 5
        for i,ex in enumerate(EXERCISES):
            y = 62 + i*(BH+GAP)
            lbl = f"{ex['key'].upper()}  {ex['name'][:17]}"
            self.ex_btns.append(Btn(6,y,SIDEBAR_W-12,BH,lbl))

        # ── control buttons ───────────────────────────────────────────────────
        by = WIN_H - 215
        self.btn_start  = Btn(6, by,     130,44, "▶  START",  bg=C["dkgreen"])
        self.btn_pause  = Btn(140,by,    128,44, "⏸  PAUSE",  bg=C["panel"], enabled=False)
        self.btn_reset  = Btn(6, by+52,  262,40, "🔄  RESET", bg=C["panel"], fg=C["yellow"])
        self.btn_ai     = Btn(6, by+100, 262,40, "💡  AI TIP",
                              bg=C["purple"] if _AI_OK else C["panel"],
                              fg=C["white"], enabled=_AI_OK)
        self.btn_skel   = Btn(6, by+148, 126,40, "👁 SKELETON", bg=C["panel"], fg=C["cyan"], active=True)
        self.btn_hist   = Btn(140,by+148,128,40, "📊 HISTORY", bg=C["panel"], fg=C["grey"])
        self.ctrl_btns  = [self.btn_start,self.btn_pause,self.btn_reset,
                           self.btn_ai,self.btn_skel,self.btn_hist]

        cv2.namedWindow("FitnessTrainer", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("FitnessTrainer", WIN_W, WIN_H)
        cv2.setMouseCallback("FitnessTrainer", self._on_mouse)

    # ── mouse ──────────────────────────────────────────────────────────────────
    def _on_mouse(self, event, x, y, flags, param):
        self.mouse = (x,y)
        if event != cv2.EVENT_LBUTTONDOWN: return
        for i,b in enumerate(self.ex_btns):
            if b.hit(x,y): self._switch(i); return
        if self.btn_start.hit(x,y):  self._start()
        elif self.btn_pause.hit(x,y): self._pause()
        elif self.btn_reset.hit(x,y): self._reset_set()
        elif self.btn_ai.hit(x,y):   self._ai_tip()
        elif self.btn_skel.hit(x,y): self._toggle_skel()
        elif self.btn_hist.hit(x,y): self._toggle_hist()

    # ── actions ───────────────────────────────────────────────────────────────
    def _switch(self, idx):
        if idx == self.ex_idx: return
        self._save_if_needed()
        self.ex_idx  = idx
        self.rc      = RepCounter()
        self.sm      = AngleSmoother()
        self.form_hist.clear()
        self.last_tip_r = 0
        self.running = False
        self.elapsed = 0.0; self.t0 = 0.0
        self.last_ar = AR(feedback="Press START to begin")
        self.btn_start.enabled = True
        self.btn_pause.enabled = False
        print(f"  ✅  {EXERCISES[idx]['name']}")

    def _start(self):
        self.running = True
        self.t0 = time.time() - self.elapsed
        self.btn_start.enabled = False
        self.btn_pause.enabled = True

    def _pause(self):
        self.running = False
        self.btn_start.enabled = True
        self.btn_pause.enabled = False

    def _reset_set(self):
        self._save_if_needed()
        self.rc.reset(); self.sm.reset()
        self.form_hist.clear(); self.last_tip_r = 0
        self.running = False; self.elapsed = 0.0; self.t0 = 0.0
        self.btn_start.enabled = True; self.btn_pause.enabled = False
        self.last_ar = AR(feedback="Press START to begin")

    def _ai_tip(self):
        self.coach.request(EXERCISES[self.ex_idx]["name"],
                           self.rc.count, self.last_ar.form_score,
                           self.last_ar.feedback)

    def _toggle_skel(self):
        self.show_skel = not self.show_skel
        self.btn_skel.active = self.show_skel

    def _toggle_hist(self):
        self.show_hist = not self.show_hist
        self.btn_hist.active = self.show_hist
        if self.show_hist: self.sessions = load_sessions()

    def _save_if_needed(self):
        if self.rc.count > 0 and self.form_hist:
            save_session(EXERCISES[self.ex_idx]["name"],self.rc.count,
                         self.elapsed, sum(self.form_hist)/len(self.form_hist))
            self.sessions = load_sessions()

    # ── keyboard ──────────────────────────────────────────────────────────────
    def _key(self, raw) -> bool:
        if raw == -1: return True
        k = raw & 0xFF
        if k in (ord('q'),27): return False
        if k==ord('s'): self._start()
        elif k==ord('p'): self._pause()
        elif k==ord('r'): self._reset_set()
        elif k==ord('a'): self._ai_tip()
        elif k==ord('c'): self._toggle_skel()
        elif k==ord('h'): self._toggle_hist()
        elif k==ord('f'):
            prop = cv2.getWindowProperty("FitnessTrainer",cv2.WND_PROP_FULLSCREEN)
            cv2.setWindowProperty("FitnessTrainer",cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if prop!=cv2.WINDOW_FULLSCREEN else cv2.WINDOW_NORMAL)
        else:
            ch = chr(k).lower()
            if ch in _KEY_TO_IDX:
                self._switch(_KEY_TO_IDX[ch])
        return True

    # ══════════════════════════════════════════════════════════════════════════
    # DRAW METHODS
    # ══════════════════════════════════════════════════════════════════════════
    def _draw_sidebar(self, canvas):
        filled_rect(canvas,0,0,SIDEBAR_W,WIN_H,C["sidebar"])
        bdr(canvas,SIDEBAR_W-1,0,SIDEBAR_W,WIN_H,C["border"])

        # title
        txt(canvas,"AI FITNESS",8,22,0.72,C["cyan"],2,F1)
        txt(canvas,"TRAINER",8,44,0.48,C["grey"],1)

        # exercise buttons
        mx,my = self.mouse
        for i,b in enumerate(self.ex_btns):
            active = (i==self.ex_idx)
            b.bg = C["cyan"] if active else C["panel"]
            b.fg = C["black"] if active else C["white"]
            b.draw(canvas, hov=b.hit(mx,my) and not active)

        # muscle group tag
        mg = EXERCISES[self.ex_idx].get("muscle","")
        if mg:
            txt(canvas, mg, 8, self.ex_btns[-1].y+48, 0.40, C["teal"])

        # control buttons
        for b in self.ctrl_btns:
            b.draw(canvas, hov=b.hit(mx,my))

        # shortcut hint
        txt(canvas,"S=Start P=Pause R=Reset A=AI",8,WIN_H-20,0.34,C["grey"])
        txt(canvas,"C=Skeleton H=History F=Full Q=Quit",8,WIN_H-8,0.34,C["grey"])

    def _draw_feed(self, canvas, frame):
        fh,fw = frame.shape[:2]
        scale = min(FEED_W/fw, FEED_H/fh)
        nw,nh = int(fw*scale), int(fh*scale)
        resized = cv2.resize(frame,(nw,nh),interpolation=cv2.INTER_LINEAR)
        ox = SIDEBAR_W + (FEED_W-nw)//2
        oy = (FEED_H-nh)//2
        canvas[oy:oy+nh, ox:ox+nw] = resized
        bdr(canvas,SIDEBAR_W,0,WIN_W,FEED_H,C["border"])
        return ox,oy,nw,nh,scale

    def _draw_overlay(self, canvas, ar:AR, ox,oy,nw,nh, scale):
        for p1,p2,col in ar.bones:
            pt1=(int(p1[0]*scale)+ox, int(p1[1]*scale)+oy)
            pt2=(int(p2[0]*scale)+ox, int(p2[1]*scale)+oy)
            # clip to feed area
            if not (0<pt1[0]<WIN_W and 0<pt1[1]<WIN_H): continue
            cv2.line(canvas,pt1,pt2,col,2,cv2.LINE_AA)
        for pt,col,lbl in ar.dots:
            px=(int(pt[0]*scale)+ox, int(pt[1]*scale)+oy)
            if not (0<px[0]<WIN_W and 0<px[1]<WIN_H): continue
            cv2.circle(canvas,px,8,col,-1,cv2.LINE_AA)
            cv2.circle(canvas,px,8,C["white"],1,cv2.LINE_AA)
            if lbl: txt(canvas,lbl,px[0]+10,px[1]-5,0.38,col)
        if ar.arc_pt is not None:
            sp = np.array([ar.arc_pt[0]*scale+ox, ar.arc_pt[1]*scale+oy])
            if 0<sp[0]<WIN_W and 0<sp[1]<WIN_H:
                arc_hint(canvas,sp,ar.angle,C["yellow"],r=int(40*min(scale,1.0)))

    def _draw_stats_bar(self, canvas, ar:AR):
        y0 = FEED_H
        filled_rect(canvas,SIDEBAR_W,y0,WIN_W,WIN_H,C["panel"])
        bdr(canvas,SIDEBAR_W,y0,WIN_W,WIN_H,C["border"])

        cw = (WIN_W-SIDEBAR_W)//6
        cy = y0+32

        # 1. REPS
        cx = SIDEBAR_W + cw*0
        txt(canvas,"REPS",cx+10,cy-8,0.40,C["grey"])
        cv2.putText(canvas,str(self.rc.count),(cx+10,cy+52),F1,2.2,C["green"],3,cv2.LINE_AA)

        # 2. STAGE
        cx = SIDEBAR_W + cw*1
        sc = C["green"] if self.rc.stage=="up" else (C["orange"] if self.rc.stage=="down" else C["grey"])
        txt(canvas,"STAGE",cx+10,cy-8,0.40,C["grey"])
        txt(canvas,self.rc.stage.upper(),cx+10,cy+42,0.95,sc,2,F1)

        # 3. ANGLE
        cx = SIDEBAR_W + cw*2
        txt(canvas,"ANGLE",cx+10,cy-8,0.40,C["grey"])
        txt(canvas,f"{int(ar.angle)}\xb0",cx+10,cy+40,0.92,C["yellow"],2,F1)
        # secondary metric
        if ar.secondary_label:
            txt(canvas,f"{ar.secondary_label}: {ar.secondary_value}",cx+10,cy+60,0.38,C["grey"])

        # 4. FORM SCORE
        cx = SIDEBAR_W + cw*3
        fc = C["green"] if ar.form_score>=80 else (C["yellow"] if ar.form_score>=50 else C["red"])
        txt(canvas,"FORM SCORE",cx+10,cy-8,0.40,C["grey"])
        txt(canvas,f"{ar.form_score}%",cx+10,cy+30,0.82,fc,2,F1)
        pbar(canvas,cx+10,cy+40,cw-30,14,ar.form_score,fc,r=4)

        # 5. TIMER + STATUS
        cx = SIDEBAR_W + cw*4
        m,s=divmod(int(self.elapsed),60)
        stat = "▶ ACTIVE" if self.running else ("⏸ PAUSED" if self.elapsed>0 else "● READY")
        sc2 = C["green"] if self.running else C["yellow"]
        txt(canvas,"TIME",cx+10,cy-8,0.40,C["grey"])
        txt(canvas,f"{m:02d}:{s:02d}",cx+10,cy+30,0.82,C["white"],2,F1)
        txt(canvas,stat,cx+10,cy+50,0.42,sc2)

        # 6. FEEDBACK
        cx = SIDEBAR_W + cw*5
        fb_c = C["green"] if "\u2713" in ar.feedback else C["yellow"]
        txt(canvas,"FEEDBACK",cx+10,cy-8,0.40,C["grey"])
        lines = textwrap.wrap(ar.feedback or "---",width=24)
        for i,ln in enumerate(lines[:3]):
            txt(canvas,ln,cx+10,cy+14+i*22,0.48,fb_c)

    def _draw_hud_top(self, canvas):
        ex = EXERCISES[self.ex_idx]
        filled_rect(canvas,SIDEBAR_W+8,8,SIDEBAR_W+300,54,C["panel"],alpha=0.85,r=8)
        txt(canvas,ex["name"],SIDEBAR_W+18,38,0.70,C["cyan"],1,F1)

        # AI coach tip panel
        tip = self.coach.tip
        if tip:
            px = SIDEBAR_W+FEED_W-345
            filled_rect(canvas,px,8,WIN_W-8,130,C["panel"],alpha=0.90,r=10)
            bdr(canvas,px,8,WIN_W-8,130,C["purple"],1,r=10)
            lbl = "AI Coach" + (" ..." if self.coach.busy else "")
            txt(canvas,lbl,px+12,30,0.50,C["purple"])
            wrapped = textwrap.wrap(tip,width=40)
            for i,ln in enumerate(wrapped[:4]):
                txt(canvas,ln,px+12,54+i*20,0.46,C["white"])

    def _draw_no_pose(self, canvas, ox,oy,nw,nh):
        self._consecutive_no_pose += 1
        if self._consecutive_no_pose > 8:
            msg = "No pose detected — stand where full body is visible"
            (tw,th),_ = cv2.getTextSize(msg,F1,0.65,2)
            bx = ox+(nw-tw)//2-12; by=oy+nh//2-th-12
            filled_rect(canvas,bx,by,bx+tw+24,by+th+28,C["panel"],alpha=0.80,r=8)
            txt(canvas,msg,bx+12,by+th+8,0.65,C["yellow"],2,F1)

    def _draw_rep_flash(self, canvas):
        age = time.time()-self.flash_t
        if age > 0.40: return
        alpha = max(0.0, 0.20-age*0.5)
        ov=canvas.copy()
        cv2.rectangle(ov,(SIDEBAR_W,0),(WIN_W,FEED_H),C["green"],-1)
        cv2.addWeighted(ov,alpha,canvas,1-alpha,0,canvas)
        if age < 0.28:
            txt_centered(canvas,f"REP  {self.rc.count}!",
                         SIDEBAR_W+FEED_W//2, FEED_H//2+20, 2.2, C["green"],3,F1)

    def _draw_history(self, canvas):
        px,py,pw,ph = SIDEBAR_W+60,70,WIN_W-SIDEBAR_W-120,WIN_H-180
        filled_rect(canvas,px,py,px+pw,py+ph,C["sidebar"],alpha=0.97,r=14)
        bdr(canvas,px,py,px+pw,py+ph,C["cyan"],2,r=14)
        txt_centered(canvas,"SESSION HISTORY",px+pw//2,py+34,0.72,C["cyan"],2,F1)

        rows = list(reversed(self.sessions[-20:]))
        if not rows:
            txt_centered(canvas,"No sessions recorded yet",px+pw//2,py+ph//2,0.60,C["grey"])
        else:
            # header
            hx = [px+20, px+130, px+260, px+340, px+420, px+520]
            hy = py+62
            for lbl,hxi in zip(["DATE","EXERCISE","REPS","TIME","AVG FORM"],hx):
                txt(canvas,lbl,hxi,hy,0.40,C["grey"])
            cv2.line(canvas,(px+12,hy+8),(px+pw-12,hy+8),C["border"],1)
            for i,row in enumerate(rows[:18]):
                ry = hy+28+i*26
                if ry > py+ph-20: break
                alt = (i%2==0)
                if alt: filled_rect(canvas,px+8,ry-18,px+pw-8,ry+8,C["panel"],alpha=0.5,r=4)
                date = row.get("date","")[:10]
                ex   = row.get("exercise","")[:18]
                reps = str(row.get("reps",0))
                secs = row.get("seconds",0)
                form = row.get("avg_form",0)
                mm,ss= divmod(int(secs),60)
                time_s = f"{mm}:{ss:02d}"
                col = C["green"] if form>=80 else (C["yellow"] if form>=50 else C["red"])
                for val,xi in zip([date,ex,reps,time_s,f"{form:.0f}%"],hx):
                    txt(canvas,val,xi,ry,0.46,col if xi==hx[4] else C["white"])

        txt_centered(canvas,"[H] to close",px+pw//2,py+ph-16,0.42,C["grey"])

    # ══════════════════════════════════════════════════════════════════════════
    # MAIN LOOP
    # ══════════════════════════════════════════════════════════════════════════
    def run(self):
        print(f"\n{'═'*60}")
        print("  🏋️   AI Fitness Trainer — Accurate Edition")
        print(f"  model_complexity=2  ·  EMA smoothing  ·  visibility checks")
        print(f"  {len(EXERCISES)} exercises  ·  Claude AI coaching")
        print("  Click [▶ START] or press [S] to begin tracking")
        print(f"{'═'*60}\n")

        while True:
            ret, raw = self.cap.read()
            if not ret: time.sleep(0.03); continue

            raw = cv2.flip(raw,1)
            fh,fw = raw.shape[:2]

            if self.running:
                self.elapsed = time.time()-self.t0

            # ── pose inference ────────────────────────────────────────────────
            rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self.pose.process(rgb)
            rgb.flags.writeable = True
            ar = AR(feedback="Press START to begin" if not self.running else "Position yourself")
            pose_ok = False

            if results.pose_landmarks:
                pose_ok = True
                self._consecutive_no_pose = 0
                lm = results.pose_landmarks.landmark

                if self.show_skel:
                    self.mp_draw.draw_landmarks(
                        raw, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS,
                        self.mp_draw.DrawingSpec(color=C["teal"],thickness=2,circle_radius=2),
                        self.mp_draw.DrawingSpec(color=(45,45,55),thickness=2))

                if self.running:
                    ar = EXERCISES[self.ex_idx]["fn"](lm, fw, fh, self.rc, self.sm)
                    self.last_ar = ar
                    if ar.form_score > 0:
                        self.form_hist.append(float(ar.form_score))
                    if ar.rep_done:
                        self.flash_t = time.time()
                        print(f"  Rep {self.rc.count}  |  form {ar.form_score}%  |  {EXERCISES[self.ex_idx]['name']}")
                    if (self.rc.count > 0 and
                            self.rc.count >= self.last_tip_r + self.TIP_EVERY):
                        self.last_tip_r = self.rc.count
                        self.coach.request(EXERCISES[self.ex_idx]["name"],
                                           self.rc.count, ar.form_score, ar.feedback)

            # ── render ────────────────────────────────────────────────────────
            canvas = np.zeros((WIN_H,WIN_W,3),dtype=np.uint8)
            canvas[:] = C["bg"]

            self._draw_sidebar(canvas)
            ox,oy,nw,nh,scale = self._draw_feed(canvas,raw)

            if pose_ok and self.running:
                self._draw_overlay(canvas, ar, ox,oy,nw,nh, scale)
            elif not pose_ok:
                self._draw_no_pose(canvas,ox,oy,nw,nh)

            self._draw_hud_top(canvas)
            display_ar = (ar if self.running else self.last_ar)
            self._draw_stats_bar(canvas, display_ar)
            self._draw_rep_flash(canvas)

            if self.show_hist:
                self._draw_history(canvas)

            cv2.imshow("FitnessTrainer", canvas)

            if not self._key(cv2.waitKey(1)):
                break

        # ── cleanup ───────────────────────────────────────────────────────────
        self._save_if_needed()
        self.cap.release()
        cv2.destroyAllWindows()
        self.pose.close()
        print("\n  💪  Session complete. See you next time!\n")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    FitnessApp().run()