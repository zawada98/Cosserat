# -*- coding: utf-8 -*-
"""
ctr_two_tubes_nr_realtime.py
============================
SCENE 1 of 2 -- interactive, real-time CTR with a genuine Newton-Raphson step.

    runSofa "ctr_two_tubes_nr_realtime.py"

Identical to ctr_two_tubes_dynamic.py in geometry, contact pipeline and GUI;
the one structural change is the integrator:

    EulerImplicitSolver              ->  NewtonRaphsonSolver
    (one linear solve per step)          + EulerImplicitNRSolver
                                         (iterate to ||r|| <= eps)

WHAT YOU WILL SEE
-----------------
The Tk control window (gui.CTRGuiBridge) is unchanged: Initialize, then the
translation and rotation sliders for both tubes.  The difference is wall-clock:
each drawn frame now costs a whole Newton loop instead of one linear solve.
Measured on this model, the loop converges LINEARLY at rho ~ 0.7-0.94 rather
than quadratically, so reaching the default tolerance takes tens of iterations
and a step costs ~0.7 s -- roughly 40x slower in real time than the
EulerImplicitSolver scene.  That is the price of actually solving the
backward-Euler equations rather than linearising them once.

"ONLY THE CONVERGED RESULT IS RENDERED"
---------------------------------------
This needs no special handling and none is added here.  SOFA's visual update
runs once per animation step, after AnimateVisitor has returned; nothing inside
OdeSolver::solve() touches the visual graph.  The intermediate Newton iterates
v^(0), v^(1), ... therefore never reach the screen -- what is drawn at the end
of step n is the state that satisfied the stopping criterion, and only that.
The per-step convergence record is written to

    ctr diagnosis/ctr_nr_realtime_convergence.csv

so a frame whose Newton loop did NOT converge (status not Converged*) is
identifiable after the fact rather than being silently indistinguishable on
screen.

TUNING
------
NR_PARAMS below overrides ctr_nr_common.NR_DEFAULTS, where the measured
convergence rates and the reasoning behind these numbers are written out in
full.  The binding criterion is relativeInitialStoppingThreshold and the cost
of meeting it is maxNbIterationsNewton; because the rate is linear, the two are
tied by iterations ~ log(tol)/log(rho) and cannot be chosen independently.
NR_PARAMS_PREVIEW is the looser pair to use while positioning the tubes.
"""

import os
import sys

import Sofa
import Sofa.Core

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ctr_nr_common import (
    INIT_DT, CONTROL_DT,
    build_ctr_scene,
    set_control_pose,
    step_toward,
    NRConvergenceLogger,
)
from gui import CTRGuiBridge


# Newton settings for interactive use.  See the long comment on
# ctr_nr_common.NR_DEFAULTS for where these numbers come from: the loop on this
# model converges LINEARLY at rho ~ 0.70 (outer tube) to ~0.94 (inner tube, the
# one in contact), so the binding criterion is the relative-to-initial one and
# the iteration ceiling is what actually bounds the cost of a drawn frame.
#
# Budget: measured here at ~0.35 s of wall clock per 20 iterations, so a
# 40-iteration step costs ~0.7 s.  The viewport therefore advances roughly
# 40x slower in real time than the EulerImplicitSolver scene.  That is the
# honest cost of converging the step rather than linearising it once, and it
# is why the offline scene exists.
NR_PARAMS = {
    'maxNbIterationsNewton': 40,
    'absoluteResidualStoppingThreshold': 1e-8,
    'relativeInitialStoppingThreshold': 1e-3,
    'maxNbIterationsLineSearch': 5,
    'updateStateWhenDiverged': True,
    'warnWhenDiverge': False,
}

# Swap this in for a responsive window when you are positioning the tubes
# rather than measuring anything.  It stops one decade short of NR_PARAMS,
# which at rho ~ 0.81 is ~11 fewer iterations per drawn frame.
NR_PARAMS_PREVIEW = {
    'maxNbIterationsNewton': 25,
    'absoluteResidualStoppingThreshold': 1e-8,
    'relativeInitialStoppingThreshold': 1e-2,
    'maxNbIterationsLineSearch': 5,
    'updateStateWhenDiverged': True,
    'warnWhenDiverge': False,
}

# Newton budget for the INITIALISATION phase only.  1 = one linear solve from
# x0 = xn, i.e. exactly EulerImplicitSolver, dissipation included.
#
# Measured on this model, init phase run both ways -- same geometry, same
# contact pipeline, same InitializationMonitor, only the integrator differing:
#
#   EulerImplicitSolver   max|v| 1.3e-04 -> 1.7e-11 m/s, settles at step 599
#   full Newton (40 it)   max|v| stays at 2e-01 .. 6e-01 m/s indefinitely
#
# The single linearisation crushes the startup transient to numerical zero.
# Converging the step removes that artificial damping, and this scene has
# almost no physical damping to replace it, so the monitor's velocity criterion
# is never met and the scene never leaves the init phase.  Initialisation only
# has to produce a valid starting configuration, so it is run the cheap,
# dissipative way; NR_PARAMS takes over for the control phase, which is what
# the scene is actually measuring.
INIT_NEWTON_ITERATIONS = 1

CONVERGENCE_CSV = os.path.join(_HERE, 'ctr diagnosis',
                               'ctr_nr_realtime_convergence.csv')


# =============================================================================
#  CONTROLLER
# =============================================================================
class CTRNewtonController(Sofa.Core.Controller):
    """
    GUI-driven actuation, same semantics as ctr_two_tubes_dynamic.CTRController:
    slider values are absolute targets, the base chases them by at most
    translation_step_m / rotation_step_rad per simulation step, and dt changes
    are ramped rather than jumped.

    The dt ramp is kept for the same reason as in the EulerImplicitSolver scene
    -- an abrupt dt change is a shock to the constraint solve, which still sits
    outside the Newton loop and is therefore no better protected here than it
    was there.  Newton convergence of the free motion says nothing about the
    constrained step.
    """

    DT_RAMP_PER_STEP = 1.02

    def __init__(self, root_node, t1_control_mo, t2_control_mo, t2_x_offset,
                 gui_bridge, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.root_node = root_node
        self.t1_control_mo = t1_control_mo
        self.t2_control_mo = t2_control_mo
        self.t2_x0 = float(t2_x_offset)
        self.gui = gui_bridge

        self._t1_pos_m = 0.0
        self._t2_pos_m = 0.0
        self._t1_angle_rad = 0.0
        self._t2_angle_rad = 0.0

        try:
            dt0 = float(self.root_node.dt.value)
        except Exception:
            dt0 = CONTROL_DT
        self._dt_current = dt0
        self._dt_target = dt0

        self._step = 0
        self._entered_control = False

    def onAnimateBeginEvent(self, event):
        self._step += 1
        snap = self.gui.snapshot()

        if snap['phase'] == 'control':
            if not self._entered_control:
                try:
                    self._dt_current = float(self.root_node.dt.value)
                except Exception:
                    pass
                self._dt_target = self._dt_current
                self._entered_control = True

            dt_req = self.gui.consume_dt_request()
            if dt_req is not None:
                self._dt_target = float(dt_req)
                print(f'[CTRNewtonController] dt target -> {self._dt_target:.6g} s '
                      f'at step {self._step}')

            if abs(self._dt_current - self._dt_target) > 1e-15:
                ratio = self._dt_target / self._dt_current
                if ratio > self.DT_RAMP_PER_STEP:
                    self._dt_current *= self.DT_RAMP_PER_STEP
                elif ratio < 1.0 / self.DT_RAMP_PER_STEP:
                    self._dt_current /= self.DT_RAMP_PER_STEP
                else:
                    self._dt_current = self._dt_target
                try:
                    self.root_node.dt = self._dt_current
                except Exception as exc:
                    print(f'[CTRNewtonController] failed to write dt: {exc!r}')

            max_step = float(snap['translation_step_m'])
            self._t1_pos_m = step_toward(
                self._t1_pos_m, snap['t1_translation_target_m'], max_step)
            self._t2_pos_m = step_toward(
                self._t2_pos_m, snap['t2_translation_target_m'], max_step)

            max_rot_step = float(snap['rotation_step_rad'])
            self._t1_angle_rad = step_toward(
                self._t1_angle_rad, snap['t1_rotation_target_rad'], max_rot_step)
            self._t2_angle_rad = step_toward(
                self._t2_angle_rad, snap['t2_rotation_target_rad'], max_rot_step)

        # 'waiting' / 'initializing': hold the cumulative pose where it is.
        set_control_pose(self.t1_control_mo, self._t1_pos_m,
                         self._t1_angle_rad, x0=0.0)
        set_control_pose(self.t2_control_mo, self._t2_pos_m,
                         self._t2_angle_rad, x0=self.t2_x0)


# =============================================================================
#  SCENE
# =============================================================================
def createScene(root_node):

    gui_bridge_holder = {}
    scene_holder = {}

    def finish_initialization():
        root_node.dt = CONTROL_DT

        # Restore the real Newton budget now that the startup transient is out.
        # The init phase runs at INIT_NEWTON_ITERATIONS for the reason spelled
        # out beside that constant: a converged step does not damp the transient
        # and InitializationMonitor's velocity criterion would never be met.
        budget = int(NR_PARAMS['maxNbIterationsNewton'])
        for key in ('t1_newton', 't2_newton'):
            try:
                scene_holder['scene'][key].maxNbIterationsNewton = budget
            except Exception as exc:
                print('[CTRNewton] could not raise the Newton budget on '
                      + key + ': ' + repr(exc))
        print('[CTRNewton] init complete; Newton budget '
              + str(INIT_NEWTON_ITERATIONS) + ' -> ' + str(budget))

        gui_bridge_holder['bridge'].signal_init_complete()

    init_params = dict(NR_PARAMS)
    init_params['maxNbIterationsNewton'] = INIT_NEWTON_ITERATIONS

    scene = build_ctr_scene(
        root_node,
        nr_params=init_params,
        with_visual=True,
        init_dt=INIT_DT,
        on_init_complete=finish_initialization,
        init_auto_open=True)
    scene_holder['scene'] = scene

    gui_bridge = CTRGuiBridge(
        root_node=root_node,
        t1_max_translation_m=0.04,
        t2_max_translation_m=0.18,
        max_rotation_target_deg=360.0,
        default_rot_step_deg=0.5,
        init_dt=INIT_DT,
        default_control_dt=CONTROL_DT,
        dt_min=1e-9, dt_max=1e-1,
        default_trans_step_um=1000,
        trans_step_min_um=100,
        trans_step_max_um=10000,
    )
    gui_bridge_holder['bridge'] = gui_bridge

    root_node.addObject(CTRNewtonController(
        name='CTRNewtonController',
        root_node=root_node,
        t1_control_mo=scene['t1_control_mo'],
        t2_control_mo=scene['t2_control_mo'],
        t2_x_offset=scene['x_t3'],
        gui_bridge=gui_bridge))

    scene['intersection_node'].addObject(NRConvergenceLogger(
        name='NRConvergenceLogger',
        solvers=[('Tube_1', scene['t1_ode'], scene['t1_newton']),
                 ('Tube_3', scene['t2_ode'], scene['t2_newton'])],
        csv_path=CONVERGENCE_CSV,
        every_n_steps=1,
        print_every=200))

    root_node.animate = False
    return root_node
