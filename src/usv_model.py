"""
USV 3-DOF Dynamic Model (Fossen's equations of motion)
Twin-propeller configuration

State: eta = [x, y, psi], nu = [u, v, r]
  x, y    : inertial position (m)
  psi     : heading (rad)
  u       : surge velocity (m/s)
  v       : sway velocity (m/s)
  r       : yaw rate (rad/s)
"""

import numpy as np


class USVModel:
    def __init__(self):
        # --- Mass & inertia (Cybership II-inspired scaled parameters) ---
        self.m   = 23.8    # kg  (vessel mass)
        self.Iz  = 1.760   # kg·m²  (moment of inertia about z)
        self.xg  = 0.046   # m   (CG offset from CO along x)

        # Added mass (diagonal dominant for slender hull)
        self.Xu_dot = -2.0
        self.Yv_dot = -10.0
        self.Yr_dot = -0.0
        self.Nr_dot = -1.0
        self.Nv_dot = -0.0

        # Linear damping
        self.Xu = -0.72253
        self.Yv = -0.88965
        self.Yr = -7.250
        self.Nv = -0.0
        self.Nr = -1.900

        # Nonlinear damping (quadratic)
        self.Xuu = -1.32742
        self.Yvv = -36.2823
        self.Nrr = -0.750

        self.lx = 0.3   # m  thruster moment arm (half-spacing)

        # --- System matrices ---
        self._build_matrices()

        # --- Environmental disturbance parameters ---
        self.Vc     = 0.1           # current speed (m/s)
        self.beta_c = np.pi / 6    # current direction (rad)
        self.Vw     = 0.5          # wind speed (m/s)
        self.beta_w = np.pi / 4    # wind direction (rad)
        self.wave_amp   = 0.05     # wave force amplitude (N / N·m)
        self.wave_omega = 0.8      # wave frequency (rad/s)

    def _build_matrices(self):
        m, Iz, xg = self.m, self.Iz, self.xg
        Xu_dot = self.Xu_dot
        Yv_dot = self.Yv_dot
        Yr_dot = self.Yr_dot
        Nr_dot = self.Nr_dot
        Nv_dot = self.Nv_dot

        self.M = np.array([
            [m - Xu_dot,        0,                  0               ],
            [0,                 m - Yv_dot,          m*xg - Yr_dot  ],
            [0,                 m*xg - Nv_dot,       Iz - Nr_dot    ]
        ])
        self.M_inv = np.linalg.inv(self.M)

    # ------------------------------------------------------------------
    def rotation_matrix(self, psi):
        c, s = np.cos(psi), np.sin(psi)
        return np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ])

    def coriolis_centripetal(self, nu):
        u, v, r = nu
        m, xg = self.m, self.xg
        Xu_dot, Yv_dot, Yr_dot, Nr_dot, Nv_dot = (
            self.Xu_dot, self.Yv_dot, self.Yr_dot, self.Nr_dot, self.Nv_dot)

        C = np.array([
            [0,                      0,   -(m - Yv_dot)*v - (m*xg - Yr_dot)*r],
            [0,                      0,    (m - Xu_dot)*u                      ],
            [(m - Yv_dot)*v + (m*xg - Yr_dot)*r, -(m - Xu_dot)*u, 0           ]
        ])
        return C

    def damping(self, nu):
        u, v, r = nu
        D = np.array([
            [-(self.Xu + self.Xuu*abs(u)), 0,             0           ],
            [0,                            -(self.Yv + self.Yvv*abs(v)), -self.Yr],
            [0,                            -self.Nv,      -(self.Nr + self.Nrr*abs(r))]
        ])
        return D

    def thruster_allocation(self, tau):
        """Convert [X, Y, N] to [T_port, T_stbd] for twin-propeller config."""
        X, N = tau[0], tau[2]
        T_port  = X/2.0 + N/(2.0*self.lx)
        T_stbd  = X/2.0 - N/(2.0*self.lx)
        return T_port, T_stbd

    def environmental_forces(self, psi, t):
        """Ocean current + wind drag + wave disturbance (body frame)."""
        # Current in body frame
        uc = self.Vc * np.cos(self.beta_c - psi)
        vc = self.Vc * np.sin(self.beta_c - psi)

        # Simple wind drag (body frame)
        uw = self.Vw * np.cos(self.beta_w - psi)
        vw = self.Vw * np.sin(self.beta_w - psi)
        Xwind = 0.5 * uw * abs(uw)
        Ywind = 0.3 * vw * abs(vw)

        # First-order wave (stochastic-like sinusoidal)
        amp = self.wave_amp
        omg = self.wave_omega
        Xwave = amp * np.sin(omg * t)
        Ywave = amp * np.cos(omg * t + 1.2)
        Nwave = amp * 0.3 * np.sin(omg * t + 2.4)

        tau_env = np.array([Xwind + Xwave, Ywind + Ywave, Nwave])
        return tau_env

    # ------------------------------------------------------------------
    def step(self, state, tau, t, dt):
        """
        Integrate one step using RK4.
        state = [x, y, psi, u, v, r]
        tau   = [X, Y, N]  (forces/moment in body frame)
        Returns new state.
        """
        def f(s, tau_):
            x_, y_, psi_, u_, v_, r_ = s
            eta_ = np.array([x_, y_, psi_])
            nu_  = np.array([u_, v_, r_])
            J = self.rotation_matrix(psi_)
            tau_env = self.environmental_forces(psi_, t)
            C = self.coriolis_centripetal(nu_)
            D = self.damping(nu_)
            nu_dot = self.M_inv @ (tau_ + tau_env - (C + D) @ nu_)
            eta_dot = J @ nu_
            return np.concatenate([eta_dot, nu_dot])

        k1 = f(state, tau)
        k2 = f(state + 0.5*dt*k1, tau)
        k3 = f(state + 0.5*dt*k2, tau)
        k4 = f(state +     dt*k3, tau)
        return state + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)

    def linearize(self, u0=0.5):
        """Return (A, B) linearized about straight-ahead at speed u0."""
        m, Iz, xg = self.m, self.Iz, self.xg
        nu0 = np.array([u0, 0.0, 0.0])
        # Numerical linearization for full 6-state system
        n = 6
        p = 3
        eps = 1e-4
        s0 = np.array([0., 0., 0., u0, 0., 0.])
        tau0 = np.zeros(3)

        def f_lin(s, tau_):
            x_, y_, psi_, u_, v_, r_ = s
            nu_ = np.array([u_, v_, r_])
            J = self.rotation_matrix(psi_)
            C = self.coriolis_centripetal(nu_)
            D = self.damping(nu_)
            nu_dot = self.M_inv @ (tau_ - (C + D) @ nu_)
            eta_dot = J @ nu_
            return np.concatenate([eta_dot, nu_dot])

        f0 = f_lin(s0, tau0)
        A = np.zeros((n, n))
        for i in range(n):
            s_p = s0.copy(); s_p[i] += eps
            A[:, i] = (f_lin(s_p, tau0) - f0) / eps

        B = np.zeros((n, p))
        for j in range(p):
            tau_p = tau0.copy(); tau_p[j] += eps
            B[:, j] = (f_lin(s0, tau_p) - f0) / eps

        return A, B
