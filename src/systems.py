import jax.numpy as jnp

def make_chain(N):
    init_pos = jnp.array([[float(i), 0.0] for i in range(N)])
    init_vel = jnp.array([[0, float(0.3 * (-1)**i)] for i in range(N)])
    springs = jnp.array([[i, i + 1] for i in range(N - 1)])
    return init_pos, init_vel, springs

def remove_rigid_motion(pos, vel):
    vel = vel - jnp.mean(vel, axis=0, keepdims=True)
    com = jnp.mean(pos, axis=0)
    r = pos - com
    L = jnp.sum(r[:, 0] * vel[:, 1] - r[:, 1] * vel[:, 0])
    I = jnp.sum(r[:, 0]**2 + r[:, 1]**2)
    omega = L / I
    vel_rot = omega * jnp.stack([-r[:, 1], r[:, 0]], axis=1)
    vel = vel - vel_rot
    return vel

def make_grid(rows, cols, spacing=1.0):
    init_pos = jnp.array([[float(j * spacing), float(i * spacing)] for i in range(rows) for j in range(cols)])
    init_vel = jnp.zeros_like(init_pos)
    springs = []
    rest_lengths = []

    for i in range(rows):
        for j in range(cols):
            idx = i * cols + j

            if j < cols - 1:
                springs.append([idx, idx + 1])
                rest_lengths.append(spacing)

            if i < rows - 1:
                springs.append([idx, idx + cols])
                rest_lengths.append(spacing)

            if i < rows - 1 and j < cols - 1:
                springs.append([idx, idx + cols + 1])
                rest_lengths.append(spacing * jnp.sqrt(2.0))

            if i < rows - 1 and j > 0:
                springs.append([idx, idx + cols - 1])
                rest_lengths.append(spacing * jnp.sqrt(2.0))

    springs = jnp.array(springs)
    rest_lengths = jnp.array(rest_lengths)

    return init_pos, init_vel, springs, rest_lengths