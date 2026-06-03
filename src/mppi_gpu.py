"""
MPPI Controller — GPU-accelerated version using CuPy.

Drops in as a replacement for MPPIController.
The K-sample rollout (the hot path) runs entirely on GPU.
Falls back to CPU (numpy) if CuPy/CUDA is not available.
"""

import numpy as np
import time

# ── Try GPU import ────────────────────────────────────────────────────────────
try:
    import cupy as cp
    # Warm up the CUDA context with a tiny operation
    _test = cp.array([1.0])
    del _test
    GPU_AVAILABLE = True
    print("[MPPI-GPU] CuPy OK — GPU:", cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
except Exception as e:
    GPU_AVAILABLE = False
    print(f"[MPPI-GPU] CuPy unavailable ({e}), falling back to CPU")
    cp = np   # alias so code works either way


def angle_wrap_np(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ── Single-kernel MPPI rollout (CUDA C via CuPy RawKernel) ───────────────────
# Each GPU thread handles ONE sample k and runs all N horizon steps.
# This eliminates the Python loop entirely → true GPU parallelism.
_MPPI_KERNEL_SRC = r"""
extern "C" __global__ void mppi_rollout(
    double*       cost_out,    // [K]
    const double* state0,      // [6]
    const double* U_pert,      // [K, N, 3] row-major
    const double* refs,        // [N+1, 4]  (xd, yd, psid, ud_ref)
    const double* obstacles,   // [n_obs, 3] (ox, oy, r_obs)
    int K, int N, int n_obs,
    double dt,
    // USV damping / Coriolis constants
    double Xu,  double Xuu,
    double Yv,  double Yvv, double Yr,
    double Nv,  double Nr,  double Nrr,
    double Xu_dot, double Yv_dot, double m_val,
    // M_inv (3x3) unpacked row-major
    double m00, double m01, double m02,
    double m10, double m11, double m12,
    double m20, double m21, double m22,
    // Cost weights
    double q_pos, double q_psi, double q_u, double q_obs
) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= K) return;

    const double PI = 3.14159265358979323846;

    double x   = state0[0], y  = state0[1], psi = state0[2];
    double u_s = state0[3], v  = state0[4], r   = state0[5];

    double total_cost = 0.0;

    for (int n = 0; n < N; n++) {
        double xd   = refs[n*4 + 0];
        double yd   = refs[n*4 + 1];
        double psid = refs[n*4 + 2];
        double ud   = refs[n*4 + 3];

        // Stage cost
        double ex   = x   - xd;
        double ey   = y   - yd;
        double dpsi = psi - psid;
        double epsi = fmod(dpsi + PI, 2.0*PI) - PI;
        double eu   = u_s - ud;
        double stage = q_pos*(ex*ex + ey*ey) + q_psi*epsi*epsi + q_u*eu*eu;

        // Obstacle repulsion
        for (int j = 0; j < n_obs; j++) {
            double ox = obstacles[j*3], oy = obstacles[j*3+1], ro = obstacles[j*3+2];
            double dist = sqrt((x-ox)*(x-ox) + (y-oy)*(y-oy));
            double pen  = ro + 1.5 - dist;
            if (pen > 0.0) stage += q_obs * pen * pen;
        }
        total_cost += stage;

        // Control input for this sample and step
        int base = k*N*3 + n*3;
        double tau0 = U_pert[base + 0];
        double tau1 = U_pert[base + 1];
        double tau2 = U_pert[base + 2];

        // Damping
        double Xu_d = -(Xu + Xuu * fabs(u_s)) * u_s;
        double Yv_d = -(Yv + Yvv * fabs(v))   * v  - Yr  * r;
        double Nr_d = -Nv * v - (Nr + Nrr * fabs(r)) * r;

        // Coriolis
        double C1 = -(m_val - Yv_dot) * v   * r;
        double C2 =  (m_val - Xu_dot) * u_s * r;

        // RHS and M_inv multiply
        double rhs0 = tau0 + Xu_d + C1;
        double rhs1 = tau1 + Yv_d + C2;
        double rhs2 = tau2 + Nr_d;

        double nu_dot0 = m00*rhs0 + m01*rhs1 + m02*rhs2;
        double nu_dot1 = m10*rhs0 + m11*rhs1 + m12*rhs2;
        double nu_dot2 = m20*rhs0 + m21*rhs1 + m22*rhs2;

        // Euler integration
        double cp_  = cos(psi), sp_ = sin(psi);
        x   += dt * (cp_*u_s - sp_*v);
        y   += dt * (sp_*u_s + cp_*v);
        psi += dt * r;
        u_s += dt * nu_dot0;
        v   += dt * nu_dot1;
        r   += dt * nu_dot2;
    }

    // Terminal cost
    double ex_T   = x   - refs[N*4 + 0];
    double ey_T   = y   - refs[N*4 + 1];
    double dpsi_T = psi - refs[N*4 + 2];
    double epsi_T = fmod(dpsi_T + PI, 2.0*PI) - PI;
    double eu_T   = u_s - refs[N*4 + 3];
    total_cost += 10.0*(q_pos*(ex_T*ex_T + ey_T*ey_T) + q_psi*epsi_T*epsi_T + q_u*eu_T*eu_T);

    cost_out[k] = total_cost;
}
"""


class MPPIControllerGPU:
    """
    GPU-accelerated MPPI.
    Identical interface to MPPIController — just swap the class name.

    With GPU:  K=2000+ samples runs in ~5ms (vs ~20ms CPU for K=600)
    Without GPU: automatically falls back to numpy (same as MPPIController)
    """

    def __init__(self, usv_model, horizon=25, dt=0.05,
                 K=2000, lam=0.8, sigma=None, use_gpu=True):
        self.usv   = usv_model
        self.N     = horizon
        self.dt    = dt
        self.K     = K
        self.lam   = lam
        self.use_gpu = use_gpu and GPU_AVAILABLE

        self.xp = cp if self.use_gpu else np   # array namespace

        if sigma is None:
            sigma = np.array([8.0, 1.0, 5.0])
        self.sigma = sigma

        # Cost weights
        self.q_pos  = 5.0
        self.q_psi  = 8.0
        self.q_u    = 2.0
        self.q_obs  = 300.0

        # Control sequence and limits on GPU/CPU
        self.U       = np.zeros((horizon, 3))
        self.tau_min = np.array([-20.0, -5.0, -10.0])
        self.tau_max = np.array([ 20.0,  5.0,  10.0])

        self.obstacles = []

        # Pre-upload USV model constants; warmup-test; compile single kernel
        self._upload_model_consts()
        self._kernel = None
        if self.use_gpu:
            self.use_gpu = self._warmup_test()
            if not self.use_gpu:
                self.xp = np
                self._upload_model_consts()
            else:
                self._kernel = self._compile_kernel()

        if self._kernel is not None:
            mode = "GPU (single-kernel)"
        elif self.use_gpu:
            mode = "GPU (CuPy loop)"
        else:
            mode = "CPU (fallback)"
        print(f"[MPPI] Initialized — K={K}, N={horizon}, dt={dt}, mode={mode}")

    # ------------------------------------------------------------------
    def _upload_model_consts(self):
        """Pre-allocate frequently-used model scalars on GPU."""
        xp = self.xp
        m = self.usv
        self._m        = float(m.m)
        self._Xu       = float(m.Xu);  self._Xuu = float(m.Xuu)
        self._Yv       = float(m.Yv);  self._Yvv = float(m.Yvv)
        self._Yr       = float(m.Yr)
        self._Nv       = float(m.Nv);  self._Nr  = float(m.Nr)
        self._Nrr      = float(m.Nrr)
        self._Yv_dot   = float(m.Yv_dot)
        self._Xu_dot   = float(m.Xu_dot)
        self._M_inv    = xp.array(m.M_inv, dtype=xp.float64)

    # ------------------------------------------------------------------
    def _warmup_test(self):
        """
        Run the actual GPU ops on a tiny dummy array.
        Returns True if GPU works end-to-end, False if JIT/headers fail.
        """
        try:
            xp = cp
            a  = xp.ones((4, 6), dtype=xp.float64)
            b  = xp.abs(a[:, 3])                      # abs — common JIT trigger
            rhs = xp.empty((4, 3), dtype=xp.float64)
            rhs[:, 0] = a[:, 0] + b
            rhs[:, 1] = a[:, 1]
            rhs[:, 2] = a[:, 2]
            M  = xp.eye(3, dtype=xp.float64)
            _  = (M @ rhs.T).T
            xp.cuda.Stream.null.synchronize()
            return True
        except Exception as e:
            print(f"[MPPI-GPU] Warmup failed ({e}); falling back to CPU")
            return False

    # ------------------------------------------------------------------
    def _compile_kernel(self):
        """Compile the single CUDA C kernel. Returns the kernel or None."""
        try:
            ker = cp.RawKernel(_MPPI_KERNEL_SRC, 'mppi_rollout')
            # Tiny test call to force compilation now
            _dummy_cost  = cp.zeros(1, dtype=cp.float64)
            _dummy_state = cp.zeros(6,  dtype=cp.float64)
            _dummy_U     = cp.zeros((1, 1, 3), dtype=cp.float64)
            _dummy_refs  = cp.zeros((2, 4), dtype=cp.float64)
            _dummy_obs   = cp.zeros((1, 3), dtype=cp.float64)
            M = self.usv.M_inv
            ker((1,), (1,), (
                _dummy_cost, _dummy_state, _dummy_U, _dummy_refs, _dummy_obs,
                1, 1, 1, self.dt,
                self._Xu, self._Xuu, self._Yv, self._Yvv, self._Yr,
                self._Nv, self._Nr,  self._Nrr, self._Xu_dot, self._Yv_dot, self._m,
                M[0,0], M[0,1], M[0,2],
                M[1,0], M[1,1], M[1,2],
                M[2,0], M[2,1], M[2,2],
                self.q_pos, self.q_psi, self.q_u, self.q_obs,
            ))
            cp.cuda.Stream.null.synchronize()
            print("[MPPI] Single CUDA kernel compiled OK")
            return ker
        except Exception as e:
            print(f"[MPPI] Kernel compilation failed ({e}); using CuPy loop")
            return None

    # ------------------------------------------------------------------
    def reset(self):
        self.U = np.zeros((self.N, 3))

    # ------------------------------------------------------------------
    def _rollout_cost_kernel(self, state0, U_pert, ref_traj, t0):
        """
        Single-kernel rollout: ONE launch handles all K samples × N steps.
        Eliminates the Python for-loop entirely.
        """
        K, N, dt = self.K, self.N, self.dt

        # Pre-fetch all N+1 reference points on CPU
        refs = np.empty((N + 1, 4), dtype=np.float64)
        for n in range(N + 1):
            eta, ud = ref_traj.at(t0 + n * dt)
            refs[n, 0] = eta[0]; refs[n, 1] = eta[1]
            refs[n, 2] = eta[2]; refs[n, 3] = ud

        # Build obstacles array (max 20, padded with zeros)
        obs_np = np.array(self.obstacles, dtype=np.float64).reshape(-1, 3) \
                 if self.obstacles else np.zeros((0, 3), dtype=np.float64)
        if len(obs_np) == 0:
            obs_np = np.zeros((1, 3), dtype=np.float64)  # dummy, n_obs=0 skips loop

        # Upload to GPU
        state0_gpu = cp.array(state0,  dtype=cp.float64)
        U_gpu      = cp.array(U_pert,  dtype=cp.float64)       # [K, N, 3]
        refs_gpu   = cp.array(refs,    dtype=cp.float64)
        obs_gpu    = cp.array(obs_np,  dtype=cp.float64)
        cost_gpu   = cp.zeros(K,       dtype=cp.float64)

        # Launch: one thread per sample
        threads = 256
        blocks  = (K + threads - 1) // threads
        M = self.usv.M_inv

        self._kernel(
            (blocks,), (threads,),
            (
                cost_gpu, state0_gpu, U_gpu, refs_gpu, obs_gpu,
                K, N, len(self.obstacles) if self.obstacles else 0,
                dt,
                self._Xu, self._Xuu, self._Yv, self._Yvv, self._Yr,
                self._Nv, self._Nr,  self._Nrr, self._Xu_dot, self._Yv_dot, self._m,
                M[0,0], M[0,1], M[0,2],
                M[1,0], M[1,1], M[1,2],
                M[2,0], M[2,1], M[2,2],
                self.q_pos, self.q_psi, self.q_u, self.q_obs,
            )
        )
        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(cost_gpu)

    # ------------------------------------------------------------------
    def _rollout_cost_gpu(self, state0, U_pert, ref_traj, t0):
        """
        GPU vectorised rollout of K samples.
        U_pert: numpy [K, N, 3]  →  uploaded to GPU inside here.
        Returns numpy [K] cost array.

        Pre-fetches the full N+1 reference horizon on CPU in one pass so
        that ref_traj.at() (a Python/numpy call) never runs inside the GPU
        dynamics loop — eliminating the CPU↔GPU serialisation penalty.
        """
        xp = self.xp
        K, N, dt = self.K, self.N, self.dt

        # ── Pre-fetch all N+1 reference points on CPU (one Python pass) ──
        xd_v   = np.empty(N + 1); yd_v  = np.empty(N + 1)
        psid_v = np.empty(N + 1); ud_v  = np.empty(N + 1)
        for n in range(N + 1):
            ref_eta, ref_u_d = ref_traj.at(t0 + n * dt)
            xd_v[n] = ref_eta[0]; yd_v[n]  = ref_eta[1]
            psid_v[n] = ref_eta[2]; ud_v[n] = ref_u_d

        # Upload to GPU
        states = xp.tile(xp.array(state0, dtype=xp.float64), (K, 1))
        U_gpu  = xp.array(U_pert, dtype=xp.float64)
        cost   = xp.zeros(K, dtype=xp.float64)

        M_inv  = self._M_inv   # already on correct device

        for n in range(N):
            xd, yd, psid, ref_u_d = xd_v[n], yd_v[n], psid_v[n], ud_v[n]

            # Position + heading error (xd, yd, psid, ref_u_d are plain Python floats)
            ex   = states[:, 0] - xd
            ey   = states[:, 1] - yd
            epsi = (states[:, 2] - psid + xp.pi) % (2.0 * xp.pi) - xp.pi
            eu   = states[:, 3] - ref_u_d

            stage = (self.q_pos * (ex**2 + ey**2)
                     + self.q_psi * epsi**2
                     + self.q_u   * eu**2)

            # Obstacle repulsion
            for ox, oy, r_obs in self.obstacles:
                dist = xp.sqrt((states[:, 0] - ox)**2 + (states[:, 1] - oy)**2)
                pen  = xp.maximum(0.0, r_obs + 1.5 - dist)
                stage += self.q_obs * pen**2

            cost += stage

            # Dynamics (vectorised Euler)
            u_v, v_v, r_v = states[:,3], states[:,4], states[:,5]
            psi_v = states[:,2]
            c = xp.cos(psi_v); s = xp.sin(psi_v)

            Xu_d = -(self._Xu + self._Xuu * xp.abs(u_v)) * u_v
            Yv_d = -(self._Yv + self._Yvv * xp.abs(v_v)) * v_v - self._Yr * r_v
            Nr_d = -self._Nv * v_v - (self._Nr + self._Nrr * xp.abs(r_v)) * r_v
            C1   = -(self._m - self._Yv_dot) * v_v * r_v
            C2   =  (self._m - self._Xu_dot) * u_v * r_v

            tau_n = U_gpu[:, n, :]
            rhs = xp.empty((K, 3), dtype=xp.float64)
            rhs[:, 0] = tau_n[:, 0] + Xu_d + C1
            rhs[:, 1] = tau_n[:, 1] + Yv_d + C2
            rhs[:, 2] = tau_n[:, 2] + Nr_d

            nu_dot = (M_inv @ rhs.T).T   # [K, 3]

            states[:, 0] += dt * (c * u_v - s * v_v)
            states[:, 1] += dt * (s * u_v + c * v_v)
            states[:, 2] += dt * r_v
            states[:, 3] += dt * nu_dot[:, 0]
            states[:, 4] += dt * nu_dot[:, 1]
            states[:, 5] += dt * nu_dot[:, 2]

        # Terminal cost  (use pre-fetched index N — no Python call needed)
        ex   = states[:, 0] - xd_v[N]
        ey   = states[:, 1] - yd_v[N]
        epsi = (states[:, 2] - psid_v[N] + xp.pi) % (2.0 * xp.pi) - xp.pi
        eu   = states[:, 3] - ud_v[N]
        cost += 10.0*(self.q_pos*(ex**2+ey**2) + self.q_psi*epsi**2 + self.q_u*eu**2)

        # Download back to CPU
        return cp.asnumpy(cost) if self.use_gpu else cost

    # ------------------------------------------------------------------
    def compute(self, state, ref_trajectory, t_current, dt):
        K, N = self.K, self.N

        # Sample noise on CPU, upload to GPU inside rollout
        eps   = np.random.randn(K, N, 3) * self.sigma[np.newaxis, np.newaxis, :]
        U_pert = np.clip(self.U[np.newaxis] + eps, self.tau_min, self.tau_max)

        if self._kernel is not None:
            S = self._rollout_cost_kernel(state.copy(), U_pert, ref_trajectory, t_current)
        else:
            S = self._rollout_cost_gpu(state.copy(), U_pert, ref_trajectory, t_current)
        beta = S.min()
        w    = np.exp(-(S - beta) / self.lam)
        w   /= w.sum() + 1e-12

        delta_U  = np.einsum('k,knj->nj', w, eps)
        self.U   = np.clip(self.U + delta_U, self.tau_min, self.tau_max)

        action   = self.U[0].copy()
        self.U[:-1] = self.U[1:]
        self.U[-1]  = 0.0
        return action
