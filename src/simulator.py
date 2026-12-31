import jax
import jax.numpy as jnp
from jax import lax
from jax.ops import segment_sum

def spring_force(pi, pj, k, l0):
    k = jnp.atleast_1d(k).reshape(-1, 1)  
    l0 = jnp.atleast_1d(l0).reshape(-1, 1)
    diff = pi - pj
    d = jnp.linalg.norm(diff, axis=1, keepdims=True)
    u = diff/d
    F = -k * (d - l0) * u
    return F

def total_spring_forces(part_pos, springs, k, l0):
    N = part_pos.shape[0]
    pi = part_pos[springs[:,0]]
    pj = part_pos[springs[:,1]]
    forces = spring_force(pi, pj, k, l0)
    f_i = segment_sum(forces, springs[:,0], num_segments=N)
    f_j = segment_sum(-forces, springs[:,1], num_segments=N)
    total_forces = f_i + f_j
    return total_forces

def damping_force(vel, c):
    return -c * vel

def total_force(part_pos, vel, springs, k, l0, c):
    ts_force = total_spring_forces(part_pos, springs, k, l0)
    dmp_force = damping_force(vel, c)
    return ts_force + dmp_force

def step(part_pos, vel, springs, k, l0, c, m, dt, anchor_idx=None):
    F_tot = total_force(part_pos, vel, springs, k, l0, c)
    a = F_tot/m
    new_vel = vel + dt * a
    new_pos = part_pos + dt * new_vel
    if anchor_idx is not None:
        new_vel = new_vel.at[anchor_idx].set(0.0)
        new_pos = new_pos.at[anchor_idx].set(part_pos[anchor_idx])
    return new_pos, new_vel

def rollout(init_pos, init_vel, springs, k, l0, c, m, dt, T, anchor_idx=None):
    def scan_step(carry, x):
        pos, vel = carry
        new_pos, new_vel = step(pos, vel, springs, k, l0, c, m, dt, anchor_idx)
        new_carry = (new_pos, new_vel)
        output = new_pos
        return new_carry, output

    init_carry = (init_pos, init_vel)
    final_carry, trajectory = lax.scan(scan_step, init_carry, None, length = T)
    return trajectory

def controlled_rollout(init_pos, init_vel, springs, k, l0, c, m, dt, controls, anchor_idx=None):
    def scan_step(carry, u):
        pos, vel = carry
        F_int = total_force(pos, vel, springs, k, l0, c)
        F_tot = F_int + u
        a = F_tot/m
        new_vel = vel + dt * a
        new_pos = pos + dt * new_vel
        if anchor_idx is not None:
            new_vel = new_vel.at[anchor_idx].set(0.0)
            new_pos = new_pos.at[anchor_idx].set(pos[anchor_idx])
        return (new_pos, new_vel), new_pos

    init_carry = (init_pos, init_vel)
    final_carry, trajectory = lax.scan(scan_step, init_carry, controls)
    return trajectory