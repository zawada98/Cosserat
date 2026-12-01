# -*- coding: utf-8 -*-
"""
ctr_nr_common.py
================
Shared scene construction for the two EulerImplicitNRSolver CTR scenes:

  ctr_two_tubes_nr_realtime.py  -- interactive, GUI-driven, drawn per time step
  ctr_two_tubes_nr_offline.py   -- headless batch solve, then replay

Everything geometric (tube parameters, Cosserat strain initialisation, hollow
tube surface, contact pipeline wiring) is imported unchanged from
ctr_two_tubes_dynamic.py.  The only structural difference introduced here is
the time integrator:

    ctr_two_tubes_dynamic.py        this module
    ------------------------        -----------------------------------------
    EulerImplicitSolver             NewtonRaphsonSolver + EulerImplicitNRSolver

WHY THIS CHANGES THE PHYSICS
----------------------------
EulerImplicitSolver performs exactly one linear solve per time step, from the
initial guess x^(0) = x_n.  No residual is ever formed, so nothing tests
whether the backward-Euler equations are satisfied; the result is a distinct
integrator -- linearised implicit Euler -- whose answer depends on that initial
guess.  EulerImplicitNRSolver instead iterates

    r(v) = M (v - v_n) - h F(x_n + h v, v)                        (second order)

to ||r|| <= eps, re-assembling the tangent at every iterate, so the step
converges to the true backward-Euler state.  The constraint solve stays
outside the Newton loop: FreeMotionAnimationLoop runs the free motion (now
iterated), then BlockGaussSeidelConstraintSolver computes lambda from the last
assembled A.  This is "scheme 1".

RENDERING
---------
No visual update happens inside OdeSolver::solve(), so intermediate Newton
iterates are structurally invisible: SOFA draws once per animation step, after
the Newton loop has terminated.  The interactive scene therefore needs no
special handling to "show only the converged result" -- it simply runs slower
per drawn frame, by roughly the number of Newton iterations.
"""

import math
import os
import sys

import Sofa
import Sofa.Core

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Geometry, tube parameters and contact-pipeline constants are reused verbatim.
from ctr_two_tubes_dynamic import (
    T1_PARAMS, T2_PARAMS,
    N_CIRCLE, DEFAULT_NORMAL, MAX_K, ALARM_DISTANCE, STIFFNESS,
    INIT_DT, CONTROL_DT,
    compute_concentric_offset,
    compute_tube_geometry,
    tube_mass,
    add_base_control_point,
    add_tube_visual,
)
from init_monitoring import InitializationMonitor


# =============================================================================
#  NEWTON-RAPHSON CONFIGURATION
# =============================================================================
#
# maxNbIterationsNewton defaults to 1 in NewtonRaphsonSolver, which would
# reproduce EulerImplicitSolver exactly -- it must be raised or the whole point
# of the scene is lost.
#
# The stopping thresholds are on
#     r(v) = M (v - v_n) - h F(x_n + h v, v)
# so their unit is momentum [kg.m/s].
#
# MEASURED CONVERGENCE (init phase, dt = 5e-3, rayleighStiffness = 0.1)
# ---------------------------------------------------------------------
# Running the loop with every stopping criterion disabled gives, for one step:
#
#   Tube_1   ||r0|| = 4.45e-02
#            it 1   7.10e-04   (ratio 1.6e-02)   <- where EulerImplicitSolver stops
#            it 2   5.99e-04
#            ...    decaying by a constant factor rho ~ 0.70 per iteration
#            it 40  1.00e-09   (ratio 2.2e-08)
#
#   Tube_3   ||r0|| = 4.81e-02
#            it 1   7.46e-05   (ratio 1.6e-03)
#            ...    rho ~ 0.94 per iteration
#            it 16  1.18e-05   (ratio 2.5e-04)
#
# The decay is LINEAR with a constant rate, never quadratic.  That is the
# signature of a surrogate tangent: SOFA's Cosserat assembles K0 + Ku only, so
# the matrix handed to the linear solve is not the Jacobian of r, and Newton
# degenerates to a fixed-point iteration with rate rho = ||I - A~^-1 A||.  The
# inner tube, which is the one in contact, sits at rho ~ 0.94 -- close enough
# to 1 that a tight absolute tolerance is simply unreachable in any sane
# iteration budget.
#
# The defaults below are chosen from those numbers rather than from a textbook:
#   * relativeInitialStoppingThreshold 1e-3 is the target reduction: three
#     decades below the initial residual, versus the ~1.6e-2 the single
#     linearisation achieves.
#   * maxNbIterationsNewton 40 is what that costs.  Under actuation rho settles
#     around 0.81, so reaching 1e-3 needs log(1e-3)/log(0.81) ~ 33 iterations;
#     at 20 the loop stops at ratio ~1.4e-2 and reports DivergedMaxIterations
#     every step.  The budget must match the rate or the tolerance is fiction.
#   * absoluteResidualStoppingThreshold 1e-8 catches genuinely quiet steps
#     (it fires during the settled phases) without being the binding criterion.
# The iteration count scales as log(tol)/log(rho), so tightening the tolerance
# by a decade costs another ~11 iterations at rho = 0.81 -- and rho itself is a
# property of the missing stiffness blocks, not something a solver setting can
# improve.
NR_DEFAULTS = {
    'maxNbIterationsNewton': 40,
    'absoluteResidualStoppingThreshold': 1e-8,
    'relativeInitialStoppingThreshold': 1e-3,
    # Successive-ratio test: "stop when ||r_k||/||r_k-1|| < threshold".  At a
    # linear rate of 0.7-0.94 this ratio never gets small, so the test is kept
    # effectively off rather than firing spuriously.
    'relativeSuccessiveStoppingThreshold': 1e-8,
    'maxNbIterationsLineSearch': 5,
    'lineSearchCoefficient': 0.5,
    # Keep the diverged state rather than rolling the step back: a rollback
    # mid-actuation freezes the tubes while the control point keeps moving,
    # which silently builds up an enormous spring load.  Combined with the rho
    # above, "DivergedMaxIterations" here means "the budget ran out", not "the
    # step blew up" -- read the residual column, not just the status.
    'updateStateWhenDiverged': True,
    'warnWhenDiverge': False,
    'warnWhenLineSearchFails': False,
}

RAYLEIGH_STIFFNESS = 0.3
RAYLEIGH_MASS = 0.0


# =============================================================================
#  INITIALISATION GATE
# =============================================================================
# InitializationMonitor suppresses its equilibrium test entirely until
# INIT_WARMUP_STEPS (init_monitoring.py: "if self._step < self.warmup_steps:
# return"), and then requires INIT_QUIET_STEPS *consecutive* sub-threshold
# steps.  So the phase can never complete before their sum, whatever the
# physics does -- a run allowed fewer init steps than this is guaranteed to
# time out with zero control steps and nothing recorded.
INIT_WARMUP_STEPS = 500
INIT_QUIET_STEPS = 100
INIT_MIN_STEPS = INIT_WARMUP_STEPS + INIT_QUIET_STEPS   # 600, a hard floor

# In practice the tubes also have to establish contact (require_contact below),
# which takes longer than the bare floor.  This is the value to budget for.
INIT_TYPICAL_STEPS = 2000


# =============================================================================
#  ONE COSSERAT TUBE, NEWTON-RAPHSON FLAVOUR
# =============================================================================
def add_cosserat_tube_nr(root_node,
                         p,
                         stiffness,
                         base_control_mo,
                         x_offset=0.0,
                         init_strategy='natural',
                         outer_params=None,
                         nr_params=None):
    """
    Identical to ctr_two_tubes_dynamic.add_cosserat_tube() except that the
    solver scope holds a NewtonRaphsonSolver driving an EulerImplicitNRSolver
    instead of a single-linearisation EulerImplicitSolver.

    Returns
    -------
    base_mo, coss_mo, tube_node, frame_node, ode_solver, newton_solver
    """
    nr = dict(NR_DEFAULTS)
    if nr_params:
        nr.update(nr_params)

    name = p['name']

    (section_lengths, rest_states, init_states,
     sec_curv_abs, frame_positions, frm_curv_abs,
     _edge_indices) = compute_tube_geometry(p, x_offset,
                                            init_strategy=init_strategy,
                                            outer_params=outer_params)

    re, ri = p['rex'], p['rin']
    mass = tube_mass(p)

    # ---- Solver scope --------------------------------------------------------
    tube_node = root_node.addChild(name)
    solver_node = tube_node.addChild('SolverNode')

    # The Newton solver owns the nonlinear loop: residual evaluation, the
    # convergence measures and the line search.  EulerImplicitNRSolver supplies
    # the residual and the tangent; it finds this object by SearchDown from its
    # own context, so it must live in the same node.
    newton_solver = solver_node.addObject(
        'NewtonRaphsonSolver',
        name='newton',
        **nr)

    ode_solver = solver_node.addObject(
        'EulerImplicitNRSolver',
        name='odesolver',
        newtonSolver=newton_solver.getLinkPath(),
        rayleighStiffness=RAYLEIGH_STIFFNESS,
        rayleighMass=RAYLEIGH_MASS,
        firstOrder=False,
        # The constraint solve belongs to FreeMotionAnimationLoop, not to the
        # ODE solver: scheme 1 keeps it strictly outside the Newton loop.
        solveConstraint=False,
        computeResidual=True)

    solver_node.addObject('SparseLDLSolver',
                          name='Solver',
                          template='CompressedRowSparseMatrixd')

    solver_node.addObject('GenericConstraintCorrection',
                          linearSolver='@Solver',
                          regularizationTerm=1e-8)

    # ---- Rigid base ----------------------------------------------------------
    rigid_base = solver_node.addChild(name + '_rigid_base')
    base_mo = rigid_base.addObject(
        'MechanicalObject',
        template='Rigid3d',
        name='cosserat_base_mo',
        position=[[x_offset, 0., 0., 0., 0., 0., 1.]],
        showObject=True,
        showObjectScale=0.001)
    rigid_base.addObject('UniformMass', name='baseMass', totalMass=1e-6)
    rigid_base.addObject(
        'RestShapeSpringsForceField',
        name='base_control_spring',
        stiffness=stiffness,
        angularStiffness=1e8,
        external_rest_shape=base_control_mo.getLinkPath(),
        external_points=[0],
        mstate='@cosserat_base_mo',
        points=[0],
        template='Rigid3d',
        activeDirections=[1, 1, 1, 1, 1, 1, 1])

    # ---- Cosserat strain state -----------------------------------------------
    coss_state = solver_node.addChild(name + '_coss_state')
    coss_mo = coss_state.addObject(
        'MechanicalObject',
        template='Vec3d',
        name='cosserat_state',
        position=init_states,
        rest_position=rest_states)
    coss_state.addObject(
        'BeamHookeLawForceField',
        name='beam_force',
        crossSectionShape='circular',
        length=section_lengths,
        radius=re,
        innerRadius=ri,
        youngModulus=p['E'],
        poissonRatio=p['v'],
        template='Vec3d')

    # ---- Output frames -- SINGLE parent (SolverNode) -------------------------
    frame_node = solver_node.addChild(name + '_frames')
    frame_node.addObject(
        'MechanicalObject',
        template='Rigid3d',
        name='FramesMO',
        position=frame_positions,
        showObject=True,
        showObjectScale=0.001)
    frame_node.addObject('UniformMass', name='mass', totalMass=mass)
    frame_node.addObject(
        'DiscreteCosseratMapping',
        name='cosseratMapping',
        curv_abs_input=sec_curv_abs,
        curv_abs_output=frm_curv_abs,
        input1='@../' + name + '_coss_state/cosserat_state',
        input2='@../' + name + '_rigid_base/cosserat_base_mo',
        output='@FramesMO',
        debug=False,
        radius=re)

    return base_mo, coss_mo, tube_node, frame_node, ode_solver, newton_solver


# =============================================================================
#  NEWTON CONVERGENCE LOGGER
# =============================================================================
class NRConvergenceLogger(Sofa.Core.Controller):
    """
    Per-step record of what the Newton loop actually did, for both tubes.

    Columns: step, time, then per tube
        <tube>_iters     Newton iterations taken this step
        <tube>_r0        ||r|| at the initial guess v^(0) = v_n   [kg.m/s]
        <tube>_residual  ||r|| after the last iterate             [kg.m/s]
        <tube>_ratio     ||r_final|| / ||r0||  -- the step's actual reduction
        <tube>_rho       mean per-iteration factor, (ratio)^(1/iters)
        <tube>_status    NewtonStatus enum name

    `rho` is the number that matters for interpreting a run.  A true Newton
    method on a consistent tangent would show it collapsing toward zero as the
    iterate approaches the root; a constant rho in (0,1) means the iteration is
    linear, i.e. the assembled tangent is a surrogate for the real Jacobian.
    rho -> 1 means the loop has stalled and more iterations buy nothing.

    NewtonRaphsonSolver.residualGraph is a Data<map<string, vector<SReal>>>
    that SofaPython3 exposes as its serialised string form,
        "residual <r0^2> <r1^2> ... <rk^2>"
    i.e. SQUARED norms, with the initial residual pushed before the loop, so
    there are (iterations + 1) entries.  The parse is guarded; on failure the
    numeric columns fall back to the solver's own `residual` Data and -1.

    A status that is not one of the Converged* values means the step did NOT
    solve the backward-Euler equations to the requested tolerance.  With
    updateStateWhenDiverged=True the state is still advanced, so these rows are
    the ones to read together with the residual column.
    """

    def __init__(self, solvers, csv_path=None, every_n_steps=1,
                 print_every=0, *args, **kwargs):
        """
        solvers : list of (label, ode_solver, newton_solver)
        """
        super().__init__(*args, **kwargs)
        self.solvers = list(solvers)
        self.csv_path = csv_path
        self.every_n_steps = max(1, int(every_n_steps))
        self.print_every = int(print_every)
        self._step = 0
        self._fh = None
        self.rows = []
        self.diverged_steps = 0

        if self.csv_path:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.csv_path)),
                            exist_ok=True)
                self._fh = open(self.csv_path, 'w', encoding='utf-8')
                header = ['step', 'time']
                for label, _, _ in self.solvers:
                    header += [f'{label}_iters', f'{label}_r0',
                               f'{label}_residual', f'{label}_ratio',
                               f'{label}_rho', f'{label}_status']
                self._fh.write(','.join(header) + '\n')
            except Exception as exc:
                print(f'[NRConvergenceLogger] cannot open {self.csv_path}: {exc!r}')
                self._fh = None

    # ------------------------------------------------------------------
    @staticmethod
    def _residual_sequence(newton_solver):
        """
        ||r|| at every iterate of the last step, [r0, r1, ... rk].
        Returns [] when the Data cannot be parsed.
        """
        try:
            tokens = str(newton_solver.residualGraph.value).split()
        except Exception:
            return []
        out = []
        for token in tokens:
            try:
                squared = float(token)
            except ValueError:
                continue  # the leading "residual" key
            out.append(math.sqrt(squared) if squared > 0.0 else 0.0)
        return out

    @staticmethod
    def _status(newton_solver):
        try:
            return str(newton_solver.status.value)
        except Exception:
            return '?'

    @staticmethod
    def _ode_residual(ode_solver):
        try:
            return float(ode_solver.residual.value)
        except Exception:
            return float('nan')

    def sample(self, step, time):
        """Collect one row without needing an animate event (batch use)."""
        row = {'step': step, 'time': time}
        any_diverged = False

        for label, ode, newton in self.solvers:
            status = self._status(newton)
            seq = self._residual_sequence(newton)

            if seq:
                iters = len(seq) - 1
                r0 = seq[0]
                rk = seq[-1]
            else:
                iters = -1
                r0 = float('nan')
                rk = self._ode_residual(ode)

            ratio = (rk / r0) if (r0 and r0 > 0.0) else float('nan')
            if iters and iters > 0 and ratio == ratio and ratio > 0.0:
                rho = ratio ** (1.0 / iters)
            else:
                rho = float('nan')

            row[f'{label}_iters'] = iters
            row[f'{label}_r0'] = r0
            row[f'{label}_residual'] = rk
            row[f'{label}_ratio'] = ratio
            row[f'{label}_rho'] = rho
            row[f'{label}_status'] = status
            if not status.startswith('Converged'):
                any_diverged = True

        if any_diverged:
            self.diverged_steps += 1
        self.rows.append(row)

        if self._fh is not None:
            cells = [str(step), f'{time:.9g}']
            for label, _, _ in self.solvers:
                cells += [str(row[f'{label}_iters']),
                          f'{row[f"{label}_r0"]:.6e}',
                          f'{row[f"{label}_residual"]:.6e}',
                          f'{row[f"{label}_ratio"]:.6e}',
                          f'{row[f"{label}_rho"]:.4f}',
                          row[f'{label}_status']]
            self._fh.write(','.join(cells) + '\n')
            self._fh.flush()
        return row

    # ------------------------------------------------------------------
    def onAnimateEndEvent(self, event):
        self._step += 1
        if self._step % self.every_n_steps:
            return
        try:
            now = float(self.getContext().getTime())
        except Exception:
            now = 0.0
        row = self.sample(self._step, now)
        if self.print_every and self._step % self.print_every == 0:
            parts = []
            for label, _, _ in self.solvers:
                parts.append(f'{label}: {row[f"{label}_iters"]} it, '
                             f'r={row[f"{label}_residual"]:.3e}, '
                             f'rho={row[f"{label}_rho"]:.2f}, '
                             f'{row[f"{label}_status"]}')
            print(f'[NR] step {self._step}  ' + ' | '.join(parts))

    def cleanup(self):
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None


# =============================================================================
#  SCENE ASSEMBLY
# =============================================================================
REQUIRED_PLUGINS = [
    'Cosserat',
    'Sofa.Component.AnimationLoop',
    'Sofa.Component.Constraint.Lagrangian.Correction',
    'Sofa.Component.Constraint.Lagrangian.Model',
    'Sofa.Component.Constraint.Lagrangian.Solver',
    'Sofa.Component.Constraint.Projective',
    'Sofa.Component.LinearSolver.Direct',
    'Sofa.Component.Mapping.Linear',
    'Sofa.Component.Mapping.NonLinear',
    'Sofa.Component.Mass',
    'Sofa.Component.ODESolver.Backward',
    'Sofa.Component.Setting',
    'Sofa.Component.SolidMechanics.Spring',
    'Sofa.Component.StateContainer',
    'Sofa.Component.Topology.Container.Constant',
    'Sofa.Component.Visual',
    'Sofa.GL.Component.Rendering3D',
    'Sofa.GUI.Component',
]


def build_ctr_scene(root_node,
                    nr_params=None,
                    with_visual=True,
                    init_dt=INIT_DT,
                    on_init_complete=None,
                    init_auto_open=False,
                    init_log_every=200):
    """
    Build the two-tube CTR with the Newton-Raphson integrator and the SSIM
    contact pipeline.  Returns a dict of handles; the caller adds whichever
    controller drives the base control points.

    with_visual=False skips the OglModel chain entirely, which is what the
    headless batch solve needs -- constructing an OglModel without a GL context
    is what makes a no-GUI run crash.
    """
    root_node.addObject('RequiredPlugin', pluginName=REQUIRED_PLUGINS)

    root_node.gravity = [0., 0., 0.]
    root_node.dt = init_dt

    root_node.addObject('DefaultVisualManagerLoop')
    root_node.addObject('FreeMotionAnimationLoop')
    root_node.addObject('BackgroundSetting', color=[1.0, 1.0, 1.0, 0])

    constraint_solver = root_node.addObject(
        'BlockGaussSeidelConstraintSolver',
        name='ConstraintSolver',
        tolerance=1e-8,
        maxIterations=500)

    root_node.addObject('Camera',
                        position=[0.5, -0.3, 0.3],
                        lookAt=[0.0, 0.08, 0.0])

    root_node.addObject('VisualStyle',
                        displayFlags='showVisualModels hideBehaviorModels '
                                     'hideCollisionModels '
                                     'hideBoundingCollisionModels '
                                     'hideForceFields '
                                     'hideInteractionForceFields '
                                     'hideWireframe '
                                     'hideMechanicalMappings')

    x_t3 = compute_concentric_offset(T1_PARAMS, T2_PARAMS)

    t1_control_mo = add_base_control_point(
        root_node, 'Tube1', base_pos=[0., 0., 0.], base_quat=[0., 0., 0., 1.])
    (t1_base_mo, t1_coss_mo, _t1_node, t1_frame_node,
     t1_ode, t1_newton) = add_cosserat_tube_nr(
        root_node=root_node,
        p=T1_PARAMS,
        x_offset=0.0,
        stiffness=STIFFNESS,
        init_strategy='natural',
        base_control_mo=t1_control_mo,
        nr_params=nr_params)

    t2_control_mo = add_base_control_point(
        root_node, 'Tube3', base_pos=[x_t3, 0., 0.], base_quat=[0., 0., 0., 1.])
    (t2_base_mo, t2_coss_mo, _t2_node, t2_frame_node,
     t2_ode, t2_newton) = add_cosserat_tube_nr(
        root_node=root_node,
        p=T2_PARAMS,
        x_offset=x_t3,
        stiffness=STIFFNESS,
        init_strategy='conform_to_outer',
        outer_params=T1_PARAMS,
        base_control_mo=t2_control_mo,
        nr_params=nr_params)

    if with_visual:
        add_tube_visual(t1_frame_node, T1_PARAMS, color=T1_PARAMS['color'])
        add_tube_visual(t2_frame_node, T2_PARAMS, color=T2_PARAMS['color'])

    # ---- Contact pipeline (unchanged from ctr_two_tubes_dynamic) ------------
    intersection_node = root_node.addChild('IntersectionNode')

    t1_MO = t1_frame_node.FramesMO
    t2_MO = t2_frame_node.FramesMO

    ssim = intersection_node.addObject(
        'SphereSweptIntersectionMethod',
        name='ssim',
        beam1Frames=t1_MO.getLinkPath() + '.position',
        beam2Frames=t2_MO.getLinkPath() + '.position',
        beam1Velocities=t1_MO.getLinkPath() + '.velocity',
        beam2Velocities=t2_MO.getLinkPath() + '.velocity',
        radius1=T1_PARAMS['rex'],
        radius2=T2_PARAMS['rex'],
        innerRadius1=T1_PARAMS['rin'],
        innerRadius2=T2_PARAMS['rin'],
        contactConfiguration='nested',
        defaultNormal=DEFAULT_NORMAL,
        broadPhaseMarginFactor=1.5)

    contact_output = t1_frame_node.addChild('contactOutput')
    t2_frame_node.addChild(contact_output)

    contact_mo = contact_output.addObject(
        'MechanicalObject', template='Vec3d',
        name='contactMO_gap',
        position=[[0., 0., 0.]] * 2 * MAX_K)

    bcm = contact_output.addObject(
        'BeamContactMapping',
        name='bcm',
        input1=t1_MO.getLinkPath(),
        input2=t2_MO.getLinkPath(),
        output=contact_mo.getLinkPath(),
        ssim=ssim.getLinkPath(),
        mappingMode='contactPoints')

    cpuc = contact_output.addObject(
        'ContactPointsUnilateralConstraint',
        name='cpuc',
        mu=0.2,
        contactTriads=bcm.getLinkPath() + '.contactTriads',
        gapSign=bcm.getLinkPath() + '.gapSign',
        activationTolerance=1e-4)

    t2_curv_abs_frames = list(
        t2_frame_node.cosseratMapping.curv_abs_output.value)
    t2_sec_curv_abs = list(
        t2_frame_node.cosseratMapping.curv_abs_input.value)

    init_monitor = intersection_node.addObject(InitializationMonitor(
        name='InitMonitor',
        t1_MO=t1_MO,
        t2_MO=t2_MO,
        bcm=bcm,
        contact_mo=contact_mo,
        t2_frame_curv_abs=t2_curv_abs_frames,
        contact_constraint=cpuc,
        vel_threshold=10e-3,
        quiet_steps=INIT_QUIET_STEPS,
        warmup_steps=INIT_WARMUP_STEPS,
        require_contact=True,
        min_contact_pairs=1,
        contact_gap_threshold=1e-4,
        log_every=init_log_every,
        auto_open=init_auto_open,
        png_path=None,
        on_init_complete=on_init_complete))

    return {
        'root': root_node,
        'constraint_solver': constraint_solver,
        'intersection_node': intersection_node,
        't1_control_mo': t1_control_mo,
        't2_control_mo': t2_control_mo,
        't1_base_mo': t1_base_mo,
        't2_base_mo': t2_base_mo,
        't1_coss_mo': t1_coss_mo,
        't2_coss_mo': t2_coss_mo,
        't1_frame_node': t1_frame_node,
        't2_frame_node': t2_frame_node,
        't1_MO': t1_MO,
        't2_MO': t2_MO,
        't1_ode': t1_ode,
        't2_ode': t2_ode,
        't1_newton': t1_newton,
        't2_newton': t2_newton,
        'ssim': ssim,
        'bcm': bcm,
        'cpuc': cpuc,
        'contact_mo': contact_mo,
        'init_monitor': init_monitor,
        'x_t3': x_t3,
        't2_frame_curv_abs': t2_curv_abs_frames,
        't2_sec_curv_abs': t2_sec_curv_abs,
    }


# =============================================================================
#  POSE HELPER
# =============================================================================
def set_control_pose(mo, tx, angle_rad, x0=0.0):
    """
    Write the external spring-control pose:
      x_world  = x0 + tx,  y = z = 0
      rotation = angle_rad about +X
    Same convention as ctr_two_tubes_dynamic.CTRController._set_pose().
    """
    half = angle_rad * 0.5
    s, c = math.sin(half), math.cos(half)
    with mo.position.writeable() as pos:
        p = list(pos[0])
        p[0] = x0 + tx
        p[1] = 0.0
        p[2] = 0.0
        p[3] = s
        p[4] = 0.0
        p[5] = 0.0
        p[6] = c
        pos[0] = p


def step_toward(current, target, max_step):
    """Move `current` toward `target` by at most `max_step`."""
    delta = target - current
    if delta > max_step:
        return current + max_step
    if delta < -max_step:
        return current - max_step
    return target
