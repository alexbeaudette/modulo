# Model Equations

## State And Input

The truck-trailer MPC state is:

```python
x = [X2, Y2, psi2, gamma]
```

The input is:

```python
u = [delta]
```

where `delta` is the physical truck front steering angle and `V1` is the signed
truck rear-axle speed supplied by the caller.

## Kinematics

```python
trailer_speed = (V1 / L1) * (L1*cos(gamma) - L1c*tan(delta)*sin(gamma))
X2_dot = trailer_speed*cos(psi2)
Y2_dot = trailer_speed*sin(psi2)
psi2_dot = (V1/L2)*sin(gamma) + (L1c/L2)*(V1/L1)*tan(delta)*cos(gamma)
gamma_dot = (V1/L1)*tan(delta) - psi2_dot
```

Wrap `psi2` and `gamma` after integration.

## Reference Columns

Validation paths use:

```text
[x, y, theta, s, kappa, direction, label]
```

Direction is `+1` for forward and `-1` for reverse.
