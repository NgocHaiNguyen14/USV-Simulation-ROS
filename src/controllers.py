"""
Controllers for USV trajectory tracking:
  - PIDController
  - LQRController
  - MPCController  (CasADi-based)
  - MPPIController (sampling-based stochastic optimal control)
"""

import numpy as np


# =====================================================================
# Helper
# =====================================================================

def angle_wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


# =====================================================================
# PID Controller
# =====================================================================

class PIDController:
    """
    Cascade PID:
      - Outer loop: position error → desired heading + surge command
      - Inner loop: heading error → yaw moment
    """

    def __init__(self):
        # Surge PID (body-frame)
        self.Kp_u   = 12.0;  self.Ki_u  = 0.1;   self.Kd_u  = 1.5
        # Heading PID — acts on LOS+cross-track blended heading error
        self.Kp_psi = 20.0;  self.Ki_psi = 0.05; self.Kd_psi = 5.0
        # LOS lookahead distance (m) — tuned for 0.5 m/s vessel speed
        self.Delta   = 3.0

        self._int_u   = 0.0
        self._int_psi = 0.0
        self._prev_e_u   = 0.0
        self._prev_e_psi = 0.0

        self.X_max = 20.0
        self.N_max = 10.0

    def reset(self):
        self._int_u = self._int_psi = 0.0
        self._prev_e_u = self._prev_e_psi = 0.0

    def compute(self, state, ref_eta, ref_u_d, dt):
        x, y, psi, u, v, r = state
        xd, yd, psid = ref_eta

        # Cross-track error (signed, body frame)
        dx_g = xd - x
        dy_g = yd - y
        c, s = np.cos(psi), np.sin(psi)
        e_ct = -s*dx_g + c*dy_g   # positive = ref is to port

        # LOS guidance with cross-track correction
        psi_los = np.arctan2(yd - y, xd - x)
        # Sideslip correction: steer toward lookahead point on path
        psi_ct  = np.arctan2(e_ct, self.Delta)
        psi_cmd = psi_los + psi_ct
        e_psi   = angle_wrap(psi_cmd - psi)

        # Surge error
        e_u = ref_u_d - u

        # Anti-windup integrators
        self._int_u   = np.clip(self._int_u   + e_u   * dt, -4.0, 4.0)
        self._int_psi = np.clip(self._int_psi + e_psi * dt, -1.5, 1.5)

        d_e_u   = (e_u   - self._prev_e_u  ) / (dt + 1e-9)
        d_e_psi = (e_psi - self._prev_e_psi) / (dt + 1e-9)

        self._prev_e_u   = e_u
        self._prev_e_psi = e_psi

        X = np.clip(self.Kp_u  *e_u   + self.Ki_u  *self._int_u   + self.Kd_u  *d_e_u,
                    -self.X_max, self.X_max)
        N = np.clip(self.Kp_psi*e_psi + self.Ki_psi*self._int_psi + self.Kd_psi*d_e_psi,
                    -self.N_max, self.N_max)

        return np.array([X, 0.0, N])


# =====================================================================
# LQR Controller
# =====================================================================

class LQRController:
    """
    LQR tracking controller using body-frame error states.
    Error expressed as [along-track, cross-track, heading, u_e, v_e, r_e].
    The body-frame formulation is correct for a vessel following curved paths.
    """

    def __init__(self, usv_model, Q=None, R=None):
        self.usv = usv_model
        A, B = usv_model.linearize(u0=0.5)
        self.A = A; self.B = B

        if Q is None:
            # Weights: [along-track, cross-track, heading, u, v, r]
            Q = np.diag([2.0, 10.0, 15.0, 3.0, 2.0, 3.0])
        if R is None:
            R = np.diag([0.3, 1.5, 0.3])

        self.K = self._care(A, B, Q, R)

    @staticmethod
    def _care(A, B, Q, R, tol=1e-8, max_iter=2000):
        """Continuous-time algebraic Riccati via Hamiltonian eigenvalue method."""
        # Build Hamiltonian
        n = A.shape[0]
        R_inv = np.linalg.inv(R)
        H = np.block([[A,            -B @ R_inv @ B.T],
                      [-Q,           -A.T            ]])
        eigvals, eigvecs = np.linalg.eig(H)
        # Select stable eigenvalues (negative real part)
        stable = eigvals.real < 0
        if stable.sum() < n:
            # Fallback: value iteration DARE with small dt
            dt = 0.02
            Ad = np.eye(n) + A*dt
            Bd = B*dt
            P = Q.copy()
            for _ in range(max_iter):
                P_new = (Q + Ad.T @ P @ Ad
                         - Ad.T @ P @ Bd @ np.linalg.inv(R + Bd.T @ P @ Bd) @ Bd.T @ P @ Ad)
                if np.max(np.abs(P_new - P)) < tol:
                    break
                P = P_new
            return np.linalg.inv(R + Bd.T @ P @ Bd) @ Bd.T @ P @ Ad
        V1 = eigvecs[:n,  stable]
        V2 = eigvecs[n:,  stable]
        P  = (V2 @ np.linalg.inv(V1)).real
        K  = R_inv @ B.T @ P
        return K

    def reset(self): pass

    def compute(self, state, ref_eta, ref_u_d, dt):
        x, y, psi, u, v, r = state
        xd, yd, psid = ref_eta

        # Position error in global frame → rotate to body frame
        dx_g = xd - x
        dy_g = yd - y
        c, s = np.cos(psi), np.sin(psi)
        # Along-track and cross-track error
        e_at =  c*dx_g + s*dy_g
        e_ct = -s*dx_g + c*dy_g

        e_psi = angle_wrap(psid - psi)
        e_u   = ref_u_d - u
        e_v   = 0.0 - v
        e_r   = 0.0 - r

        err = np.array([e_at, e_ct, e_psi, e_u, e_v, e_r])
        tau = self.K @ err

        tau[0] = np.clip(tau[0], -20.0, 20.0)
        tau[1] = np.clip(tau[1], -5.0,   5.0)
        tau[2] = np.clip(tau[2], -10.0, 10.0)
        return tau


# =====================================================================
# MPC Controller
# =====================================================================

class MPCController:
    """
    Nonlinear MPC using CasADi multiple-shooting over a short horizon.
    Minimises tracking error + control effort.
    """

    def __init__(self, usv_model, horizon=10, dt=0.1):
        try:
            import casadi as ca
        except ImportError:
            raise ImportError("CasADi required for MPC: pip install casadi")

        self.ca  = ca
        self.usv = usv_model
        self.N   = horizon
        self.dt  = dt

        # Cost weights — large position/velocity tracking, small control penalty
        self.Q = np.diag([8.0, 8.0, 6.0, 4.0, 1.0, 1.0])
        self.R = np.diag([0.05, 0.5, 0.05])

        # Input constraints
        self.tau_min = np.array([-20.0, -5.0, -10.0])
        self.tau_max = np.array([ 20.0,  5.0,  10.0])

        self._build_solver()
        self._prev_u = np.zeros((horizon, 3))

    def _build_solver(self):
        ca = self.ca
        N, dt = self.N, self.dt
        m, Iz, xg = self.usv.m, self.usv.Iz, self.usv.xg

        nx, nu_ = 6, 3

        # Decision vars
        X  = ca.SX.sym('X',  nx, N+1)
        U  = ca.SX.sym('U',  nu_, N)
        P  = ca.SX.sym('P',  nx + nx*(N+1))  # init state + reference trajectory

        Q_ca = ca.diag(ca.DM([8.0, 8.0, 6.0, 4.0, 1.0, 1.0]))
        R_ca = ca.diag(ca.DM([0.05, 0.5, 0.05]))

        obj = ca.SX(0)
        constraints = []

        # Initial state constraint
        x0 = P[:nx]
        constraints.append(X[:, 0] - x0)

        for k in range(N):
            xk   = X[:, k]
            uk   = U[:, k]
            xk_ref = P[nx + k*nx : nx + (k+1)*nx]

            # Stage cost
            e = xk - xk_ref
            # Wrap heading error
            psi_err = ca.atan2(ca.sin(e[2]), ca.cos(e[2]))
            e_mod = ca.vertcat(e[0], e[1], psi_err, e[3], e[4], e[5])
            obj += ca.mtimes([e_mod.T, Q_ca, e_mod]) + ca.mtimes([uk.T, R_ca, uk])

            # Discrete dynamics (Euler — fast enough for short dt inside CasADi)
            xn = self._casadi_dynamics(xk, uk, dt)
            constraints.append(X[:, k+1] - xn)

        # Terminal cost
        e_T = X[:, N] - P[nx + N*nx : nx + (N+1)*nx]
        psi_err_T = ca.atan2(ca.sin(e_T[2]), ca.cos(e_T[2]))
        e_T_mod = ca.vertcat(e_T[0], e_T[1], psi_err_T, e_T[3], e_T[4], e_T[5])
        obj += 5.0 * ca.mtimes([e_T_mod.T, Q_ca, e_T_mod])

        # Pack
        opt_vars  = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        g         = ca.vertcat(*constraints)

        nlp = {'x': opt_vars, 'f': obj, 'g': g, 'p': P}
        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 100,
            'ipopt.tol': 1e-4,
            'print_time': 0,
        }
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
        self.nx, self.nu_ = nx, nu_
        self.N_horizon = N

    def _casadi_dynamics(self, xk, uk, dt):
        ca = self.ca
        x, y, psi, u, v, r = xk[0], xk[1], xk[2], xk[3], xk[4], xk[5]
        X_f, Y_f, N_f = uk[0], uk[1], uk[2]

        m = self.usv.m; Iz = self.usv.Iz; xg = self.usv.xg
        M_inv = ca.DM(self.usv.M_inv)

        # Rotation
        c = ca.cos(psi); s = ca.sin(psi)
        x_dot   = c*u - s*v
        y_dot   = s*u + c*v
        psi_dot = r

        # Nonlinear damping
        Xu_damp = -(self.usv.Xu + self.usv.Xuu*ca.fabs(u))*u
        Yv_damp = -(self.usv.Yv + self.usv.Yvv*ca.fabs(v))*v - self.usv.Yr*r
        Nr_damp = -self.usv.Nv*v - (self.usv.Nr + self.usv.Nrr*ca.fabs(r))*r

        # Coriolis (simplified)
        Yv_dot_val = self.usv.Yv_dot
        Xu_dot_val = self.usv.Xu_dot
        C1 = -(m - Yv_dot_val)*v*r
        C2 =  (m - Xu_dot_val)*u*r
        C3 = 0.0

        tau_body = ca.vertcat(X_f + Xu_damp + C1,
                              Y_f + Yv_damp + C2,
                              N_f + Nr_damp + C3)
        nu_dot = M_inv @ tau_body

        next_state = ca.vertcat(
            x   + dt * x_dot,
            y   + dt * y_dot,
            psi + dt * psi_dot,
            xk[3] + dt * nu_dot[0],
            xk[4] + dt * nu_dot[1],
            xk[5] + dt * nu_dot[2],
        )
        return next_state

    def _euler_step_np(self, s, tau):
        """Numpy forward Euler step (for warm-start only)."""
        usv = self.usv
        x, y, psi, u, v, r = s
        c, sp = np.cos(psi), np.sin(psi)
        x_dot   = c*u - sp*v
        y_dot   = sp*u + c*v
        psi_dot = r
        Xu_d = -(usv.Xu + usv.Xuu*abs(u))*u
        Yv_d = -(usv.Yv + usv.Yvv*abs(v))*v - usv.Yr*r
        Nr_d = -usv.Nv*v - (usv.Nr + usv.Nrr*abs(r))*r
        C1 = -(usv.m - usv.Yv_dot)*v*r
        C2 =  (usv.m - usv.Xu_dot)*u*r
        rhs = np.array([tau[0]+Xu_d+C1, tau[1]+Yv_d+C2, tau[2]+Nr_d])
        nu_dot = usv.M_inv @ rhs
        return np.array([x_dot, y_dot, psi_dot, nu_dot[0], nu_dot[1], nu_dot[2]])

    def reset(self):
        self._prev_u = np.zeros((self.N_horizon, 3))

    def compute(self, state, ref_trajectory, t_current, dt):
        ca = self.ca
        N  = self.N_horizon
        nx, nu_ = self.nx, self.nu_

        # Build reference horizon
        ref_seq = np.zeros(nx + nx*(N+1))
        ref_seq[:nx] = state
        for k in range(N+1):
            t_k = t_current + k * self.dt
            ref_eta, ref_u_d = ref_trajectory.at(t_k)
            ref_seq[nx + k*nx + 0] = ref_eta[0]
            ref_seq[nx + k*nx + 1] = ref_eta[1]
            ref_seq[nx + k*nx + 2] = ref_eta[2]
            ref_seq[nx + k*nx + 3] = ref_u_d
            ref_seq[nx + k*nx + 4] = 0.0
            ref_seq[nx + k*nx + 5] = 0.0

        # Initial guess: shift previous solution
        x_init = np.zeros((nx, N+1))
        x_init[:, 0] = state
        u_init = np.vstack([self._prev_u[1:], self._prev_u[-1:]])
        # Forward simulate with warm-start controls to get good x_init
        s = state.copy()
        for k in range(N):
            uk = u_init[k]
            s = s + self.dt * self._euler_step_np(s, uk)
            x_init[:, k+1] = s

        opt_init = np.concatenate([x_init.flatten('F'), u_init.flatten()])

        # Bounds
        lbg = np.zeros(nx * (N+1))
        ubg = np.zeros(nx * (N+1))
        lbx = np.full(nx*(N+1) + nu_*N, -1e9)
        ubx = np.full(nx*(N+1) + nu_*N,  1e9)
        for k in range(N):
            offset = nx*(N+1) + k*nu_
            lbx[offset:offset+nu_] = self.tau_min
            ubx[offset:offset+nu_] = self.tau_max

        try:
            sol = self.solver(x0=opt_init, lbx=lbx, ubx=ubx,
                              lbg=lbg, ubg=ubg, p=ref_seq)
            opt_val = np.array(sol['x']).flatten()
            u_opt   = opt_val[nx*(N+1):].reshape(N, nu_)
            self._prev_u = u_opt
            return u_opt[0]
        except Exception:
            return self._prev_u[0] if self._prev_u is not None else np.zeros(3)


# =====================================================================
# MPPI Controller
# =====================================================================

class MPPIController:
    """
    Model Predictive Path Integral (MPPI) controller.
    Williams et al., 2016 — information-theoretic approach.

    Samples K rollouts of the system dynamics, weights by cost,
    returns the optimal control update.
    """

    def __init__(self, usv_model, horizon=20, dt=0.05,
                 K=500, lam=1.0, sigma=None):
        self.usv = usv_model
        self.N   = horizon
        self.dt  = dt
        self.K   = K       # number of samples
        self.lam = lam     # temperature

        if sigma is None:
            sigma = np.array([8.0, 1.0, 5.0])
        self.sigma = sigma  # noise std per control channel

        # Cost weights
        self.q_pos  = 5.0
        self.q_psi  = 8.0
        self.q_u    = 2.0
        self.r_ctrl = 0.001
        self.q_obs  = 300.0   # obstacle avoidance penalty

        # Nominal control sequence [N, 3]
        self.U = np.zeros((horizon, 3))

        # Control limits
        self.tau_min = np.array([-20.0, -5.0, -10.0])
        self.tau_max = np.array([ 20.0,  5.0,  10.0])

        # Obstacles: list of (x, y, radius) — set externally
        self.obstacles = []   # [(ox, oy, r), ...]

    def reset(self):
        self.U = np.zeros((self.N, 3))

    def _rollout_cost(self, state0, U_perturbed, ref_traj, t0):
        """Fast vectorised rollout of K samples simultaneously."""
        K, N, dt = self.K, self.N, self.dt
        usv = self.usv

        # state shape: [K, 6]
        states = np.tile(state0, (K, 1))
        cost   = np.zeros(K)

        for n in range(N):
            t_n = t0 + n * dt
            ref_eta, ref_u_d = ref_traj.at(t_n)
            xd, yd, psid = ref_eta

            # Position + heading error
            ex  = states[:, 0] - xd
            ey  = states[:, 1] - yd
            epsi = angle_wrap(states[:, 2] - psid)
            eu   = states[:, 3] - ref_u_d

            stage = (self.q_pos  * (ex**2 + ey**2)
                     + self.q_psi * epsi**2
                     + self.q_u   * eu**2)

            # Obstacle avoidance penalty (static islands + dynamic ships)
            for ox, oy, r_obs in self.obstacles:
                dist = np.sqrt((states[:,0]-ox)**2 + (states[:,1]-oy)**2)
                # Smooth repulsion: large cost inside radius, decays outside
                penetration = np.maximum(0.0, r_obs + 1.5 - dist)
                stage += self.q_obs * penetration**2

            cost += stage

            # Apply perturbed control
            tau_n = U_perturbed[:, n, :]  # [K, 3]

            # Vectorised single-step (Euler for speed inside MPPI)
            x, y, psi = states[:,0], states[:,1], states[:,2]
            u, v, r   = states[:,3], states[:,4], states[:,5]

            c = np.cos(psi); s_psi = np.sin(psi)
            x_dot   = c*u - s_psi*v
            y_dot   = s_psi*u + c*v
            psi_dot = r

            # Damping + Coriolis (vectorised)
            Xu_d = -(usv.Xu + usv.Xuu*np.abs(u))*u
            Yv_d = -(usv.Yv + usv.Yvv*np.abs(v))*v - usv.Yr*r
            Nr_d = -usv.Nv*v - (usv.Nr + usv.Nrr*np.abs(r))*r

            C1 = -(usv.m - usv.Yv_dot)*v*r
            C2 =  (usv.m - usv.Xu_dot)*u*r

            tau_eff = tau_n.copy()
            tau_eff[:, 0] += Xu_d + C1
            tau_eff[:, 1] += Yv_d + C2
            tau_eff[:, 2] += Nr_d

            nu_dot = (usv.M_inv @ tau_eff.T).T  # [K, 3]

            states[:, 0] += dt * x_dot
            states[:, 1] += dt * y_dot
            states[:, 2] += dt * psi_dot
            states[:, 3] += dt * nu_dot[:, 0]
            states[:, 4] += dt * nu_dot[:, 1]
            states[:, 5] += dt * nu_dot[:, 2]

        # Terminal cost
        ref_eta_T, ref_u_d_T = ref_traj.at(t0 + N*dt)
        ex  = states[:, 0] - ref_eta_T[0]
        ey  = states[:, 1] - ref_eta_T[1]
        epsi = angle_wrap(states[:, 2] - ref_eta_T[2])
        eu   = states[:, 3] - ref_u_d_T
        cost += 10.0*(self.q_pos*(ex**2+ey**2) + self.q_psi*epsi**2 + self.q_u*eu**2)

        return cost

    def compute(self, state, ref_trajectory, t_current, dt):
        K, N = self.K, self.N

        # Sample noise [K, N, 3]
        eps = np.random.randn(K, N, 3) * self.sigma[np.newaxis, np.newaxis, :]

        # Perturbed controls
        U_pert = self.U[np.newaxis, :, :] + eps  # [K, N, 3]
        # Clip to limits
        U_pert = np.clip(U_pert, self.tau_min, self.tau_max)

        # Rollouts
        S = self._rollout_cost(state.copy(), U_pert, ref_trajectory, t_current)

        # Importance weights
        beta  = S.min()
        w     = np.exp(-(S - beta) / self.lam)
        w    /= w.sum() + 1e-12

        # Weighted update
        delta_U = np.einsum('k,knj->nj', w, eps)
        self.U   = np.clip(self.U + delta_U, self.tau_min, self.tau_max)

        action = self.U[0].copy()

        # Shift horizon
        self.U[:-1] = self.U[1:]
        self.U[-1]  = 0.0

        return action
