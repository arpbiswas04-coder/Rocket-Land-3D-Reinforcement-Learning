"""Training-only reference controller. Never called by learned playback."""
import math
import numpy as np


def teacher_action(env):
    if env.contacts.any(): return np.array([-1, 0, 0, 0], dtype=np.float32)
    p, v, r = env.position, env.velocity, env.rotation
    h = p[2]-env.REST_Z
    roll = math.atan2(r[2, 1], r[2, 2])
    pitch = math.asin(float(np.clip(-r[2, 0], -1, 1)))
    yaw = math.atan2(r[1, 0], r[0, 0])
    alignment_time = max(4., np.linalg.norm(p[:2])/1.5+np.linalg.norm(v[:2])+5)
    target_vz = -float(np.clip(h/alignment_time, .35, 5))
    if h < 3: target_vz = -min(1.2, max(.25, h*.6))
    predicted_vz = v[2]+.12*(env.throttles[0]*env.MAX_ENGINE*r[2, 2]/1200-9.81)
    az = float(np.clip(2.5*(target_vz-predicted_vz), -5, 9))
    ax, ay = np.clip(-.3*p[:2]-v[:2], -2, 2)
    bx, by = math.cos(yaw)*ax+math.sin(yaw)*ay, -math.sin(yaw)*ax+math.cos(yaw)*ay
    desired_pitch, desired_roll = np.clip([bx/(9.81+az), -by/(9.81+az)], -.15, .15)
    angular_accel = np.array([12*(desired_roll-roll), 12*(desired_pitch-pitch), 0])-np.array([6, 6, 2])*env.omega
    torque = env.model.body_inertia[env.rocket]*angular_accel
    force = float(np.clip(1200*(9.81+az)/max(.8, r[2, 2]), 0, env.MAX_ENGINE))
    gimbals = np.clip(np.array([-torque[1], torque[0]])/max(1, force*3.8), -env.MAX_GIMBAL, env.MAX_GIMBAL)
    return np.array([2*force/env.MAX_ENGINE-1, *gimbals/env.MAX_GIMBAL, np.clip(torque[2]/400, -1, 1)], dtype=np.float32)
