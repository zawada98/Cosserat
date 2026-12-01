# -*- coding: utf-8 -*-
"""
ctr_two_tubes_nr_offline.py
===========================
SCENE 2 of 2 -- offline (batch) CTR solve with EulerImplicitNRSolver, then
replay of the recorded result.

    runSofa "ctr_two_tubes_nr_offline.py"            replay in runSofa's viewport
    python  "ctr_two_tubes_nr_offline.py"            replay in its own GL window
    python  "ctr_two_tubes_nr_offline.py" run.npz    replay a saved run

Both launchers do the same thing.  The script owns the batch loop itself so it
can step the scene with no viewer attached; under runSofa that loop runs inside
createScene(), before runSofa starts its GUI, and the finished replay is built
into the node runSofa then displays.

FLOW
----
    +--------------------+
    | Tk input dialog    |   translation / rotation targets, per-step caps,
    |                    |   total control steps, dt, Newton settings
    +---------+----------+
              | Run
              v
    +--------------------+
    | headless solve     |   no OglModel is built at all -- constructing one
    | progress bar       |   without a GL context is what makes a no-GUI run
    | step / res / iters |   crash.  FramesMO poses are recorded per step.
    +---------+----------+
              | done: converged | loose steps | aborted
              v
    +-----------------------------------+
    | [ Play ] [ Save ] [ Load... ]     |
    +---------+-------------------------+
              |
              v
    +--------------------+
    | GL replay          |   runSofa's viewport, or a standalone glfw window
    +--------------------+

WHY THE REPLAY SCENE HAS NO SOLVER
----------------------------------
The recording is the sequence of converged FramesMO poses.  Replaying it means
writing those poses back into a Rigid3d MechanicalObject and letting
UpdateMappingVisitor push them through RigidMapping -> visMO -> OglModel.
Re-running any solver during playback would re-derive the state and defeat the
purpose of having solved it offline.

RUN LENGTH
----------
The number of control steps is explicit -- the dialog's "Control steps" field.
The run stops there whether or not anything has settled, and whether or not the
commanded target was reached; the summary reports both.  The initialisation
phase is separate and is gated by InitializationMonitor (velocity + contact
criterion), capped by "Init steps (max)".
"""

import json
import math
import os
import sys
import time
import traceback

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import Sofa
import Sofa.Core
import Sofa.Simulation
import Sofa.Gui
import SofaRuntime

from ctr_nr_common import (
    T1_PARAMS, T2_PARAMS,
    INIT_DT, CONTROL_DT,
    INIT_WARMUP_STEPS, INIT_QUIET_STEPS,
    INIT_MIN_STEPS, INIT_TYPICAL_STEPS,
    REQUIRED_PLUGINS,
    build_ctr_scene,
    set_control_pose,
    step_toward,
    add_tube_visual,
    NRConvergenceLogger,
)

DEFAULT_OUTPUT_DIR = os.path.join(_HERE, 'ctr diagnosis')
PREFERRED_GUIS = ['glfw', 'imgui', 'qglviewer', 'qt']
NL = os.linesep


# =============================================================================
#  RUN PARAMETERS
# =============================================================================
class RunParams:
    """Everything the dialog collects.  SI units unless the name says otherwise."""

    def __init__(self):
        self.t1_translation_m = 0.0
        self.t1_rotation_deg = 0.0
        self.t2_translation_m = 0.04
        self.t2_rotation_deg = 270.0

        self.translation_step_um = 200.0    # per-step cap on base translation
        self.rotation_step_deg = 0.5        # per-step cap on base rotation

        # 'sequential' -- translate to the target first, then rotate, the way
        #                 a CTR is actually driven (and what
        #                 AutomatedCTRController in ctr_two_tubes_dynamic does).
        # 'simultaneous' -- both axes chase at once; shorter, but insertion and
        #                 twist are superposed so you cannot tell which caused
        #                 what.
        self.actuation_mode = 'sequential'

        self.control_steps = 1600
        self.control_dt = CONTROL_DT
        self.init_dt = INIT_DT
        # Must exceed ctr_nr_common.INIT_MIN_STEPS or the phase cannot finish.
        self.max_init_steps = 4000

        # See the long comment on ctr_nr_common.NR_DEFAULTS: the loop converges
        # linearly at rho ~ 0.8, so a 1e-3 reduction costs ~33 iterations and
        # the budget has to match the rate or the tolerance is fiction.
        self.newton_max_iterations = 40
        self.newton_abs_tolerance = 1e-8
        self.newton_rel_tolerance = 1e-3

        # SEPARATE NEWTON BUDGET FOR THE INITIALISATION PHASE
        # ---------------------------------------------------
        # 1 means "one linear solve from x0 = xn", which is exactly what
        # EulerImplicitSolver does -- numerical dissipation included.
        #
        # That dissipation is not incidental: measured on this model with the
        # init phase run both ways, same geometry, same contact pipeline, same
        # monitor, only the integrator differing,
        #
        #   EulerImplicitSolver     max|v| 1.3e-04 -> 1.7e-11 m/s, settles @599
        #   full Newton (40 it)     max|v| stays at 2e-01 .. 6e-01 m/s, forever
        #
        # The single linearisation crushes the startup transient to numerical
        # zero; converging the step removes that damping, and this scene has
        # almost no physical damping to replace it (gravity 0, rayleighMass 0).
        # InitializationMonitor's velocity criterion can then never be met and
        # the run times out with nothing recorded.
        #
        # Initialisation is not the experiment -- it only has to produce a valid
        # starting configuration -- so it is run the cheap, dissipative way and
        # the full Newton budget is restored for the control phase, which is
        # what the scene is actually measuring.  Set this equal to
        # newton_max_iterations to opt out and iterate the init phase too.
        self.init_newton_iterations = 1

        # Mass-proportional damping.  0 reproduces the original scene, where the
        # single linearisation supplied the damping for free; a converged step
        # does not, so the control phase needs a real damping term or it never
        # stops moving.  Measured over 200 control steps at 40 Newton iterations:
        #
        #   rayleighMass    max|v| at control step 50 / 100 / 150 / 200  [m/s]
        #   ------------    -----------------------------------------------
        #        0          1.09e+00  4.39e-01  1.14e+00  7.96e-01   (no trend)
        #        5          5.06e-01  8.58e-01  6.12e-01  9.53e-01   (no trend)
        #       50          5.34e-03  3.36e-03  2.74e-03  2.23e-03   decaying
        #      200          1.18e-03  8.84e-04  4.71e-04  4.30e-04   decaying
        #
        # 50 is the smallest value tested that actually damps; 200 is available
        # if a run still looks lively.  This is a modelling choice and it does
        # change the dynamics -- it is not a numerical detail, and it should be
        # stated alongside any result taken from these runs.
        self.rayleigh_mass = 50.0

        self.record_every = 1
        self.output_dir = DEFAULT_OUTPUT_DIR

    # -- derived ------------------------------------------------------------
    @property
    def translation_step_m(self):
        return self.translation_step_um * 1e-6

    @property
    def rotation_step_rad(self):
        return math.radians(self.rotation_step_deg)

    def translation_steps(self):
        """Steps for the slowest translation axis to reach its target."""
        if self.translation_step_m <= 0:
            return 0
        return int(math.ceil(max(abs(self.t1_translation_m),
                                 abs(self.t2_translation_m))
                             / self.translation_step_m))

    def rotation_steps(self):
        """Steps for the slowest rotation axis to reach its target."""
        if self.rotation_step_deg <= 0:
            return 0
        return int(math.ceil(max(abs(self.t1_rotation_deg),
                                 abs(self.t2_rotation_deg))
                             / self.rotation_step_deg))

    def steps_needed(self):
        """
        Steps the per-step caps need to finish APPLYING the commanded pose --
        i.e. to move the control point, not for the tubes to settle behind it.
        Shown next to the "Control steps" field so a too-short run is visible
        before it is started rather than after.

        Sequential mode runs the two phases back to back, so they add; in
        simultaneous mode both axes advance in the same step, so the slower one
        alone sets the count.
        """
        tx = self.translation_steps()
        rot = self.rotation_steps()
        if self.actuation_mode == 'sequential':
            return tx + rot
        return max(tx, rot)

    def nr_params(self):
        """Newton settings for the INIT phase; the control budget is restored
        by BatchRunner once InitializationMonitor fires."""
        return {
            'maxNbIterationsNewton': int(self.init_newton_iterations),
            'absoluteResidualStoppingThreshold': float(self.newton_abs_tolerance),
            'relativeInitialStoppingThreshold': float(self.newton_rel_tolerance),
            'relativeSuccessiveStoppingThreshold': 1e-8,
            'maxNbIterationsLineSearch': 5,
            'updateStateWhenDiverged': True,
            'warnWhenDiverge': False,
        }

    def as_dict(self):
        return {k: v for k, v in vars(self).items()}


# =============================================================================
#  OFFLINE ACTUATION CONTROLLER
# =============================================================================
class OfflineActuationController(Sofa.Core.Controller):
    """
    Same target-chase semantics as the interactive scene, but the targets come
    from RunParams instead of sliders and never change during the run.

    While state['phase'] is 'init' the control points are held at their starting
    pose, exactly as CTRController does during initialisation; the chase begins
    only once InitializationMonitor has fired.
    """

    def __init__(self, params, state, t1_control_mo, t2_control_mo,
                 t2_x_offset, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.p = params
        self.state = state
        self.t1_control_mo = t1_control_mo
        self.t2_control_mo = t2_control_mo
        self.t2_x0 = float(t2_x_offset)

        self.t1_pos_m = 0.0
        self.t2_pos_m = 0.0
        self.t1_angle_rad = 0.0
        self.t2_angle_rad = 0.0

        self.target_reached_step = None
        self.translation_done_step = None

    def onAnimateBeginEvent(self, event):
        if self.state.get('phase') == 'control':
            max_step = self.p.translation_step_m
            max_rot = self.p.rotation_step_rad
            # control_step is incremented after this event fires, so the step
            # currently being computed is control_step + 1.
            step_now = self.state.get('control_step', 0) + 1

            sequential = self.p.actuation_mode == 'sequential'
            do_translate = True
            do_rotate = True
            if sequential:
                # Insertion first, twist afterwards, so the two contributions
                # to the shape can be told apart in the recording.  The rotation
                # phase does not begin until every translation axis has arrived.
                do_rotate = self.translation_at_target()
                do_translate = not do_rotate
                if do_rotate and self.translation_done_step is None:
                    self.translation_done_step = step_now
                    self.state['translation_done_step'] = step_now
                    print('[OfflineActuation] translation complete at control '
                          'step ' + str(step_now) + '; starting rotation')

            if do_translate:
                self.t1_pos_m = step_toward(self.t1_pos_m,
                                            self.p.t1_translation_m, max_step)
                self.t2_pos_m = step_toward(self.t2_pos_m,
                                            self.p.t2_translation_m, max_step)
            if do_rotate:
                self.t1_angle_rad = step_toward(
                    self.t1_angle_rad,
                    math.radians(self.p.t1_rotation_deg), max_rot)
                self.t2_angle_rad = step_toward(
                    self.t2_angle_rad,
                    math.radians(self.p.t2_rotation_deg), max_rot)

            if self.target_reached_step is None and self.at_target():
                self.target_reached_step = step_now

        set_control_pose(self.t1_control_mo, self.t1_pos_m,
                         self.t1_angle_rad, x0=0.0)
        set_control_pose(self.t2_control_mo, self.t2_pos_m,
                         self.t2_angle_rad, x0=self.t2_x0)

    def translation_at_target(self):
        return (abs(self.t1_pos_m - self.p.t1_translation_m) < 1e-12
                and abs(self.t2_pos_m - self.p.t2_translation_m) < 1e-12)

    def rotation_at_target(self):
        return (abs(self.t1_angle_rad
                    - math.radians(self.p.t1_rotation_deg)) < 1e-12
                and abs(self.t2_angle_rad
                        - math.radians(self.p.t2_rotation_deg)) < 1e-12)

    def at_target(self):
        return self.translation_at_target() and self.rotation_at_target()


# =============================================================================
#  RECORDING
# =============================================================================
class Recording:
    """Converged FramesMO poses per recorded step, plus the run's verdict."""

    def __init__(self, params):
        self.params = params
        self.times = []
        self.t1_frames = []
        self.t2_frames = []
        self.status = 'incomplete'
        self.init_steps = 0
        self.control_steps_done = 0
        self.diverged_steps = 0
        self.target_reached_step = None
        self.wall_clock_s = 0.0
        self.error = None

    def append(self, t, t1_pos, t2_pos):
        self.times.append(float(t))
        self.t1_frames.append(np.array(t1_pos, dtype=np.float32, copy=True))
        self.t2_frames.append(np.array(t2_pos, dtype=np.float32, copy=True))

    @property
    def n_frames(self):
        return len(self.times)

    def converged(self):
        return self.status == 'complete' and self.diverged_steps == 0

    def summary(self):
        lines = []
        if self.status == 'error':
            return 'Run FAILED: ' + str(self.error)
        if self.status == 'aborted':
            lines.append('Run ABORTED by user.')
        elif self.status == 'init-timeout':
            lines.append('Initialisation did NOT settle within '
                         + str(self.params.max_init_steps) + ' steps.')
        else:
            lines.append('Run complete: ' + str(self.control_steps_done)
                         + ' control steps after ' + str(self.init_steps)
                         + ' init steps.')

        if self.diverged_steps == 0 and self.status == 'complete':
            lines.append('Newton converged on every step.')
        elif self.diverged_steps:
            lines.append('Newton did NOT reach the tolerance on '
                         + str(self.diverged_steps) + ' of '
                         + str(self.control_steps_done)
                         + ' CONTROL steps (init steps run at a budget of 1 by '
                           'design and are not counted). At a linear rate this '
                           'usually means the iteration budget ran out, not '
                           'that the step blew up -- read the residual column '
                           'of the CSV.')

        if self.target_reached_step is not None:
            lines.append('Commanded pose reached at control step '
                         + str(self.target_reached_step) + '.')
        elif self.status == 'complete':
            lines.append('Commanded pose NOT reached: the per-step caps need ~'
                         + str(self.params.steps_needed())
                         + ' steps, the run had '
                         + str(self.params.control_steps) + '.')

        lines.append(str(self.n_frames) + ' frames recorded in '
                     + format(self.wall_clock_s, '.1f') + ' s wall clock.')
        return NL.join(lines)

    def save(self, path):
        np.savez_compressed(
            path,
            times=np.asarray(self.times, dtype=np.float32),
            t1_frames=np.asarray(self.t1_frames, dtype=np.float32),
            t2_frames=np.asarray(self.t2_frames, dtype=np.float32),
            meta=json.dumps({
                'params': self.params.as_dict(),
                'status': self.status,
                'init_steps': self.init_steps,
                'control_steps_done': self.control_steps_done,
                'diverged_steps': self.diverged_steps,
                'target_reached_step': self.target_reached_step,
                'wall_clock_s': self.wall_clock_s,
                'T1_PARAMS': {k: v for k, v in T1_PARAMS.items()},
                'T2_PARAMS': {k: v for k, v in T2_PARAMS.items()},
            }))
        return path

    @staticmethod
    def load(path):
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data['meta']))
        rec = Recording(RunParams())
        for k, v in meta.get('params', {}).items():
            if hasattr(rec.params, k):
                setattr(rec.params, k, v)
        rec.times = list(data['times'])
        rec.t1_frames = list(data['t1_frames'])
        rec.t2_frames = list(data['t2_frames'])
        rec.status = meta.get('status', 'complete')
        rec.init_steps = meta.get('init_steps', 0)
        rec.control_steps_done = meta.get('control_steps_done', 0)
        rec.diverged_steps = meta.get('diverged_steps', 0)
        rec.target_reached_step = meta.get('target_reached_step')
        rec.wall_clock_s = meta.get('wall_clock_s', 0.0)
        return rec


# =============================================================================
#  BATCH SOLVE
# =============================================================================
class BatchRunner:
    """
    Owns the headless simulation.  Stepping is driven from outside in chunks
    (see the pump() closure in run_dialog) so the Tk event loop stays responsive
    without a worker thread -- SOFA is touched only from the main thread.
    """

    def __init__(self, params):
        self.p = params
        self.recording = Recording(params)
        self.state = {'phase': 'init', 'control_step': 0}
        self.root = None
        self.scene = None
        self.controller = None
        self.logger = None
        self.init_step = 0
        self.control_step = 0
        self.finished = False
        self._t0 = None

    # ------------------------------------------------------------------
    def build(self):
        SofaRuntime.importPlugin('Sofa.Component')

        # A distinct name from the replay root, so the two graphs are easy to
        # tell apart in any log line that prints the node.
        self.root = Sofa.Core.Node('batchRoot')

        def on_init_complete():
            self.root.dt = self.p.control_dt
            self.state['phase'] = 'control'
            self.recording.init_steps = self.init_step

            # Hand the control phase the real Newton budget.  The init phase ran
            # at init_newton_iterations so it would actually settle; from here
            # on the step is genuinely converged, which is the point of scheme 1.
            budget = int(self.p.newton_max_iterations)
            for key in ('t1_newton', 't2_newton'):
                try:
                    self.scene[key].maxNbIterationsNewton = budget
                except Exception as exc:
                    print('[BatchRunner] could not raise the Newton budget on '
                          + key + ': ' + repr(exc))
            print('[BatchRunner] init settled after ' + str(self.init_step)
                  + ' steps; Newton budget ' + str(self.p.init_newton_iterations)
                  + ' -> ' + str(budget))

            # The init phase ran at a budget of 1 on purpose, so every one of its
            # steps reports DivergedMaxIterations by construction -- counting
            # them would put ~600 phantom failures in the summary and make
            # Recording.converged() permanently false.  Only the control phase
            # is asked to converge, so the tally starts here.
            self.logger.diverged_steps = 0

        # RAYLEIGH_MASS is module-level state on ctr_nr_common, read when the
        # solver objects are constructed, so it must be set before the build.
        import ctr_nr_common as _common
        _common.RAYLEIGH_MASS = float(self.p.rayleigh_mass)

        self.scene = build_ctr_scene(
            self.root,
            nr_params=self.p.nr_params(),
            with_visual=False,          # no GL context in a batch run
            init_dt=self.p.init_dt,
            on_init_complete=on_init_complete,
            init_auto_open=False,
            init_log_every=0)

        self.controller = self.root.addObject(OfflineActuationController(
            name='OfflineActuation',
            params=self.p,
            state=self.state,
            t1_control_mo=self.scene['t1_control_mo'],
            t2_control_mo=self.scene['t2_control_mo'],
            t2_x_offset=self.scene['x_t3']))

        os.makedirs(self.p.output_dir, exist_ok=True)
        self.logger = NRConvergenceLogger(
            name='NRConvergenceLogger',
            solvers=[('Tube_1', self.scene['t1_ode'], self.scene['t1_newton']),
                     ('Tube_3', self.scene['t2_ode'], self.scene['t2_newton'])],
            csv_path=os.path.join(self.p.output_dir,
                                  'ctr_nr_offline_convergence.csv'),
            every_n_steps=1)

        Sofa.Simulation.init(self.root)
        self.root.animate = True
        self._t0 = time.time()

    # ------------------------------------------------------------------
    def step_chunk(self, n):
        """Advance at most n steps.  Returns False once the run is over."""
        for _ in range(n):
            if self.finished:
                return False

            dt = float(self.root.dt.value)
            Sofa.Simulation.animate(self.root, dt)

            in_control = self.state['phase'] == 'control'
            if in_control:
                self.control_step += 1
                self.state['control_step'] = self.control_step
            else:
                self.init_step += 1

            total_step = self.init_step + self.control_step
            self.logger.sample(total_step, float(self.root.getTime()))

            if in_control and (self.control_step % self.p.record_every == 0):
                self.recording.append(
                    self.root.getTime(),
                    self.scene['t1_MO'].position.value,
                    self.scene['t2_MO'].position.value)

            if not in_control and self.init_step >= self.p.max_init_steps:
                self._finish('init-timeout')
                return False
            if in_control and self.control_step >= self.p.control_steps:
                self._finish('complete')
                return False
        return True

    # ------------------------------------------------------------------
    def abort(self):
        if not self.finished:
            self._finish('aborted')

    def _finish(self, status):
        self.finished = True
        rec = self.recording
        rec.status = status
        rec.control_steps_done = self.control_step
        rec.init_steps = self.init_step
        rec.diverged_steps = self.logger.diverged_steps
        rec.target_reached_step = self.controller.target_reached_step
        rec.wall_clock_s = time.time() - (self._t0 or time.time())
        self.logger.cleanup()
        try:
            Sofa.Simulation.unload(self.root)
        except Exception:
            pass

    # ------------------------------------------------------------------
    def progress(self):
        """(fraction, label) for the progress widgets."""
        if self.state['phase'] == 'init':
            frac = self.init_step / max(1, self.p.max_init_steps)
            label = ('initialising  ' + str(self.init_step) + '/'
                     + str(self.p.max_init_steps)
                     + '  (settles on its own criterion)')
        else:
            frac = self.control_step / max(1, self.p.control_steps)
            label = ('solving  ' + str(self.control_step) + '/'
                     + str(self.p.control_steps))

        row = self.logger.rows[-1] if self.logger.rows else None
        if row:
            label += ('   T1: ' + str(row['Tube_1_iters']) + ' it, r='
                      + format(row['Tube_1_residual'], '.2e') + ', rho='
                      + format(row['Tube_1_rho'], '.2f')
                      + '   T3: ' + str(row['Tube_3_iters']) + ' it, r='
                      + format(row['Tube_3_residual'], '.2e') + ', rho='
                      + format(row['Tube_3_rho'], '.2f'))
        return min(1.0, frac), label


# =============================================================================
#  REPLAY
# =============================================================================
class ReplayController(Sofa.Core.Controller):
    """
    Writes one recorded pose set per animation step into the two replay
    MechanicalObjects.  UpdateMappingVisitor then pushes them through
    RigidMapping -> visMO -> OglModel, so the viewport shows exactly the states
    the offline Newton solve converged to -- nothing is re-solved.
    """

    def __init__(self, recording, t1_mo, t2_mo, loop=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rec = recording
        self.t1_mo = t1_mo
        self.t2_mo = t2_mo
        self.loop = loop
        self.frame = 0

    def onAnimateBeginEvent(self, event):
        n = self.rec.n_frames
        if n == 0:
            return
        if self.frame >= n:
            self.frame = 0 if self.loop else n - 1

        self._write(self.t1_mo, self.rec.t1_frames[self.frame])
        self._write(self.t2_mo, self.rec.t2_frames[self.frame])
        self.frame += 1

    @staticmethod
    def _write(mo, poses):
        with mo.position.writeable() as dst:
            for i in range(min(len(dst), len(poses))):
                dst[i] = poses[i]


def _add_common_root_objects(root, dt):
    """
    Plugins, loops and display settings shared by the replay scene and the
    placeholder.  The animation loop is added here unconditionally: a root
    without one makes SOFA print

        "An animation loop is required, but has not been found."

    and substitute a DefaultAnimationLoop -- the symptom of a scene handed back
    empty.
    """
    root.addObject('RequiredPlugin', pluginName=REQUIRED_PLUGINS)
    root.gravity = [0., 0., 0.]
    root.dt = float(dt)

    root.addObject('DefaultAnimationLoop')
    root.addObject('DefaultVisualManagerLoop')
    root.addObject('BackgroundSetting', color=[1.0, 1.0, 1.0, 0])
    root.addObject('Camera', position=[0.5, -0.3, 0.3], lookAt=[0.0, 0.08, 0.0])
    root.addObject('VisualStyle',
                   displayFlags='showVisualModels hideBehaviorModels '
                                'hideCollisionModels hideBoundingCollisionModels '
                                'hideForceFields hideInteractionForceFields '
                                'hideWireframe hideMechanicalMappings')
    return root


def populate_replay_scene(root, recording):
    """
    Fill `root` with the visual-only replay graph: no ODE solver, no constraint
    solver, no contact.  Used by the standalone viewer and by createScene(), so
    runSofa gets a real scene in the node it handed us.
    """
    _add_common_root_objects(root, recording.params.control_dt)

    mos = []
    for params, frames in ((T1_PARAMS, recording.t1_frames),
                           (T2_PARAMS, recording.t2_frames)):
        node = root.addChild(params['name'] + '_replay')
        mo = node.addObject(
            'MechanicalObject',
            template='Rigid3d',
            name='FramesMO',
            position=[list(map(float, pose)) for pose in frames[0]],
            showObject=False)
        add_tube_visual(node, params, color=params['color'])
        mos.append(mo)

    root.addObject(ReplayController(name='ReplayController',
                                    recording=recording,
                                    t1_mo=mos[0],
                                    t2_mo=mos[1],
                                    loop=True))
    root.animate = True
    return root


def populate_placeholder_scene(root, message):
    """
    A valid but empty scene, for when the dialog closes without producing
    anything to show.  It still carries an animation loop so runSofa does not
    warn, and it prints why the viewport is empty.
    """
    _add_common_root_objects(root, CONTROL_DT)
    print('=' * 70)
    print(message)
    print('=' * 70)
    return root


def build_replay_scene(recording):
    """Standalone variant: create the root node as well."""
    return populate_replay_scene(Sofa.Core.Node('root'), recording)


def pick_gui():
    """First of PREFERRED_GUIS this build actually registers, or None."""
    plugin_for = {'glfw': 'SofaGLFW', 'imgui': 'SofaImGui'}
    for candidate in PREFERRED_GUIS:
        try:
            SofaRuntime.importPlugin(plugin_for.get(candidate, 'Sofa.GUI.Qt'))
        except Exception:
            pass
        if candidate in Sofa.Gui.GUIManager.ListSupportedGUI():
            return candidate
    return None


def play(recording):
    """Open a GL window on the replay scene.  Blocks until the window closes."""
    if recording.n_frames == 0:
        print('[replay] nothing recorded, nothing to play.')
        return

    gui = pick_gui()
    if gui is None:
        print('[replay] no interactive GUI available in this build; supported: '
              + ', '.join(Sofa.Gui.GUIManager.ListSupportedGUI()))
        return

    root = build_replay_scene(recording)
    Sofa.Simulation.init(root)

    Sofa.Gui.GUIManager.Init('ctr_nr_replay', gui)
    Sofa.Gui.GUIManager.createGUI(root, __file__)
    Sofa.Gui.GUIManager.SetDimension(1200, 800)
    root.animate = True
    print('[replay] ' + str(recording.n_frames) + ' frames, ' + gui
          + ' viewer. The recording loops.')
    Sofa.Gui.GUIManager.MainLoop(root)
    Sofa.Gui.GUIManager.closeGUI()


# =============================================================================
#  TK FRONT END
# =============================================================================
def run_dialog(under_runsofa=False):
    """
    Show the input dialog, run the solve, and return
        {'recording': Recording | None, 'play': bool}

    `under_runsofa` only changes wording and what the Play button promises:
    standalone, Play opens its own GL window after this function returns; under
    runSofa, Play hands the recording back to createScene(), which builds it
    into the node runSofa is about to display.
    """
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    params = RunParams()
    result = {'recording': None, 'play': False}

    win = tk.Tk()
    win.title('CTR / EulerImplicitNRSolver -- offline solve')
    win.geometry('780x720')

    win.minsize(700, 520)

    main = ttk.Frame(win, padding=12)
    main.pack(fill='both', expand=True)

    # The button bar is created and packed FIRST, against the bottom edge.
    # pack() honours call order, so anything packed later with expand=True can
    # only take the space that is left -- whereas a bar packed after such a
    # widget gets squeezed off the window entirely on a short screen, which is
    # what hid the Run button.  Reserve its strip up front and let the progress
    # panel shrink instead.
    btns = ttk.Frame(main)
    btns.pack(side='bottom', fill='x', pady=(8, 0))

    play_label = 'Show in viewer' if under_runsofa else 'Play'

    # Packed bottom-up straight after the bar, for the same reason: a widget
    # packed against the bottom only keeps its space if it claims it before
    # the expanding progress panel does.
    hint = ttk.Label(
        main,
        text='After a run finishes press "' + play_label
             + '". "Open earlier .npz" is only for replaying a run saved in a '
               'previous session -- it is not needed for this one.',
        foreground='#666', wraplength=700, justify='left')
    hint.pack(side='bottom', fill='x', pady=(6, 0))

    fields = {}

    def add_field(parent, row, label, key, value, hint=''):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', pady=2)
        var = tk.StringVar(value=str(value))
        ttk.Entry(parent, textvariable=var, width=14).grid(
            row=row, column=1, sticky='w', padx=6)
        if hint:
            ttk.Label(parent, text=hint, foreground='#666').grid(
                row=row, column=2, sticky='w')
        fields[key] = var
        return var

    # ---- Actuation ---------------------------------------------------------
    act = ttk.LabelFrame(main, text='Commanded pose (absolute targets)', padding=8)
    act.pack(fill='x', pady=4)
    add_field(act, 0, 'Tube_1 translation', 't1_translation_m',
              params.t1_translation_m, 'm  (outer tube)')
    add_field(act, 1, 'Tube_1 rotation', 't1_rotation_deg',
              params.t1_rotation_deg, 'deg about +X')
    add_field(act, 2, 'Tube_3 translation', 't2_translation_m',
              params.t2_translation_m, 'm  (inner tube)')
    add_field(act, 3, 'Tube_3 rotation', 't2_rotation_deg',
              params.t2_rotation_deg, 'deg about +X')

    # ---- Rate limits -------------------------------------------------------
    rate = ttk.LabelFrame(main, text='Per-step caps', padding=8)
    rate.pack(fill='x', pady=4)
    add_field(rate, 0, 'Translation step', 'translation_step_um',
              params.translation_step_um, 'um / step')
    add_field(rate, 1, 'Rotation step', 'rotation_step_deg',
              params.rotation_step_deg, 'deg / step')

    ttk.Label(rate, text='Order').grid(row=2, column=0, sticky='w', pady=2)
    mode_var = tk.StringVar(value=params.actuation_mode)
    mode_box = ttk.Combobox(rate, textvariable=mode_var, width=12,
                            state='readonly',
                            values=('sequential', 'simultaneous'))
    mode_box.grid(row=2, column=1, sticky='w', padx=6)
    ttk.Label(rate, text='sequential = translate fully, then rotate',
              foreground='#666').grid(row=2, column=2, sticky='w')

    # ---- Run length --------------------------------------------------------
    run = ttk.LabelFrame(main, text='Run length', padding=8)
    run.pack(fill='x', pady=4)
    add_field(run, 0, 'Control steps', 'control_steps', params.control_steps, '')
    need_label = ttk.Label(run, text='', foreground='#a60')
    need_label.grid(row=0, column=3, sticky='w', padx=8)
    add_field(run, 1, 'Control dt', 'control_dt', params.control_dt, 's')
    add_field(run, 2, 'Init dt', 'init_dt', params.init_dt, 's')
    add_field(run, 3, 'Init steps (max)', 'max_init_steps',
              params.max_init_steps,
              'must exceed ' + str(INIT_MIN_STEPS)
              + '; budget ~' + str(INIT_TYPICAL_STEPS))
    add_field(run, 4, 'Record every', 'record_every', params.record_every,
              'steps per recorded frame')

    # ---- Newton ------------------------------------------------------------
    nr = ttk.LabelFrame(main, text='Newton-Raphson', padding=8)
    nr.pack(fill='x', pady=4)
    add_field(nr, 0, 'Max iterations', 'newton_max_iterations',
              params.newton_max_iterations, 'per time step')
    add_field(nr, 1, 'Absolute ||r|| tol', 'newton_abs_tolerance',
              params.newton_abs_tolerance, 'kg.m/s')
    add_field(nr, 2, 'Relative ||r||/||r0|| tol', 'newton_rel_tolerance',
              params.newton_rel_tolerance, 'the criterion that actually binds')
    add_field(nr, 3, 'Init-phase iterations', 'init_newton_iterations',
              params.init_newton_iterations,
              '1 = EulerImplicitSolver, so the startup transient damps out')
    add_field(nr, 4, 'Rayleigh mass damping', 'rayleigh_mass',
              params.rayleigh_mass, '0 = as the original scene')

    # ---- Progress ----------------------------------------------------------
    prog_frame = ttk.LabelFrame(main, text='Progress', padding=8)
    prog_frame.pack(fill='both', expand=True, pady=6)
    bar = ttk.Progressbar(prog_frame, mode='determinate', maximum=1000)
    bar.pack(fill='x', pady=4)

    # height=6 rather than 9: this is the widget that absorbs a short window,
    # and it scrolls, so losing rows here costs nothing while losing the
    # button bar costs the dialog.
    text_row = ttk.Frame(prog_frame)
    text_row.pack(fill='both', expand=True)
    status = tk.Text(text_row, height=6, wrap='word')
    status.pack(side='left', fill='both', expand=True)
    status_scroll = ttk.Scrollbar(text_row, orient='vertical',
                                  command=status.yview)
    status_scroll.pack(side='right', fill='y')
    status.configure(yscrollcommand=status_scroll.set)

    status.insert('end', 'Set the parameters above and press Run.' + NL)
    status.configure(state='disabled')

    def log(msg):
        status.configure(state='normal')
        status.insert('end', str(msg) + NL)
        status.see('end')
        status.configure(state='disabled')

    def set_line(msg):
        """Overwrite the last line -- used for the per-chunk progress line."""
        status.configure(state='normal')
        status.delete('end-2l', 'end-1l')
        status.insert('end-1c', str(msg) + NL)
        status.see('end')
        status.configure(state='disabled')

    # ---- Buttons (into the bar reserved at the bottom above) ---------------
    run_btn = ttk.Button(btns, text='Run')
    run_btn.pack(side='left')
    abort_btn = ttk.Button(btns, text='Abort', state='disabled')
    abort_btn.pack(side='left', padx=6)
    play_btn = ttk.Button(btns, text=play_label, state='disabled')
    play_btn.pack(side='left', padx=6)
    save_btn = ttk.Button(btns, text='Save recording', state='disabled')
    save_btn.pack(side='left', padx=6)
    # Kept well away from the run/replay buttons: this one has nothing to do
    # with the run in progress, and its old "Load recording..." label read like
    # the way to see the result that had just been computed.
    ttk.Button(btns, text='Quit', command=win.destroy).pack(side='right')
    load_btn = ttk.Button(btns, text='Open earlier .npz...')
    load_btn.pack(side='right', padx=6)

    # ------------------------------------------------------------------
    def read_params():
        for key, var in fields.items():
            raw = var.get().strip()
            current = getattr(params, key)
            try:
                setattr(params, key,
                        int(raw) if isinstance(current, int) else float(raw))
            except ValueError:
                raise ValueError(key + ': cannot read "' + raw + '"')
        params.actuation_mode = mode_var.get()
        if params.control_steps < 1:
            raise ValueError('control_steps must be >= 1')
        if params.record_every < 1:
            raise ValueError('record_every must be >= 1')
        # A hard floor, not a preference: InitializationMonitor ignores its own
        # equilibrium test for the first INIT_WARMUP_STEPS and then wants
        # INIT_QUIET_STEPS consecutive quiet steps, so anything below their sum
        # times out with certainty -- zero control steps, nothing recorded, and
        # minutes of wall clock gone.  Refuse it up front instead.
        if params.max_init_steps <= INIT_MIN_STEPS:
            raise ValueError(
                'Init steps (max) = ' + str(params.max_init_steps)
                + ' can never succeed.' + NL
                + 'InitializationMonitor suppresses its check until step '
                + str(INIT_WARMUP_STEPS)
                + ' and then needs ' + str(INIT_QUIET_STEPS)
                + ' consecutive quiet steps, so the phase cannot finish before '
                + str(INIT_MIN_STEPS) + '.' + NL
                + 'Contact also has to form first -- use ~'
                + str(INIT_TYPICAL_STEPS) + '.')
        return params

    def refresh_need(*_):
        try:
            read_params()
        except ValueError:
            need_label.configure(text='')
            return
        need = params.steps_needed()
        if need > params.control_steps:
            need_label.configure(text='needs ~' + str(need)
                                 + ' steps to reach the target')
        else:
            need_label.configure(text='target reached by step ~' + str(need))

    for var in fields.values():
        var.trace_add('write', refresh_need)
    refresh_need()

    runner = {'obj': None}

    def on_run():
        try:
            read_params()
        except ValueError as exc:
            messagebox.showerror('Invalid input', str(exc))
            return

        run_btn.configure(state='disabled')
        abort_btn.configure(state='normal')
        play_btn.configure(state='disabled')
        save_btn.configure(state='disabled')
        log('')
        log('Building scene (Newton: <= ' + str(params.newton_max_iterations)
            + ' it, ||r|| <= ' + format(params.newton_abs_tolerance, 'g')
            + ', ||r||/||r0|| <= ' + format(params.newton_rel_tolerance, 'g')
            + ') ...')
        win.update_idletasks()

        try:
            r = BatchRunner(params)
            r.build()
        except Exception:
            log('Scene construction FAILED:')
            log(traceback.format_exc())
            run_btn.configure(state='normal')
            abort_btn.configure(state='disabled')
            return

        runner['obj'] = r
        log('Solving ...')
        log('')
        win.after(1, pump)

    def on_abort():
        if runner['obj']:
            runner['obj'].abort()

    def pump():
        r = runner['obj']
        if r is None:
            return
        try:
            alive = r.step_chunk(5)
        except Exception:
            r.recording.status = 'error'
            r.recording.error = traceback.format_exc()
            r.finished = True
            alive = False

        frac, label = r.progress()
        bar['value'] = frac * 1000
        set_line(label)

        if alive and not r.finished:
            win.after(1, pump)
        else:
            finish()

    def finish():
        r = runner['obj']
        abort_btn.configure(state='disabled')
        run_btn.configure(state='normal')
        rec = r.recording
        result['recording'] = rec
        log('')
        log('=' * 64)
        log(rec.summary())
        log('Convergence log: '
            + os.path.join(params.output_dir, 'ctr_nr_offline_convergence.csv'))
        log('=' * 64)

        if rec.n_frames > 0 and rec.status in ('complete', 'aborted'):
            play_btn.configure(state='normal')
            save_btn.configure(state='normal')
            if rec.converged():
                play_btn.configure(text=play_label)
            else:
                play_btn.configure(text=play_label + ' ('
                                   + str(rec.diverged_steps) + ' loose steps)')
            play_btn.focus_set()
            log('Press "' + play_label + '" to watch it, or "Save recording" '
                'to keep it for later.')
        else:
            log('Nothing playable was produced.')
            run_btn.focus_set()

    def on_play():
        result['play'] = True
        win.destroy()

    def on_save():
        rec = result['recording']
        if rec is None:
            return
        path = filedialog.asksaveasfilename(
            title='Save recording',
            defaultextension='.npz',
            initialdir=params.output_dir,
            initialfile='ctr_nr_offline_run.npz',
            filetypes=[('NumPy archive', '*.npz')])
        if path:
            rec.save(path)
            log('Saved: ' + path)

    def on_load():
        # Guard against discarding a run that is in memory and not yet saved.
        # This button sits next to Quit and stays enabled throughout, so it is
        # the one a stray Space or Return is most likely to reach.
        rec_in_memory = result.get('recording')
        if rec_in_memory is not None and rec_in_memory.n_frames > 0:
            if not messagebox.askokcancel(
                    'Discard the current run?',
                    'This opens a run saved in an EARLIER session and replaces '
                    'the ' + str(rec_in_memory.n_frames) + ' frames currently '
                    'in memory.' + NL + NL
                    + 'To view the run that just finished, cancel this and '
                      'press "' + play_label + '" instead.'):
                return

        path = filedialog.askopenfilename(
            title='Open a run saved by "Save recording" in an earlier session',
            initialdir=params.output_dir,
            filetypes=[('NumPy archive', '*.npz')])
        if not path:
            return
        try:
            rec = Recording.load(path)
        except Exception:
            log('Could not read that file:')
            log(traceback.format_exc())
            return
        result['recording'] = rec
        log('')
        log('Loaded: ' + path)
        log(rec.summary())
        play_btn.configure(state='normal', text=play_label)
        save_btn.configure(state='normal')

    run_btn.configure(command=on_run)
    abort_btn.configure(command=on_abort)
    play_btn.configure(command=on_play)
    save_btn.configure(command=on_save)
    load_btn.configure(command=on_load)

    # Park the keyboard on the button that is actually wanted at each stage.
    # Without this, Tk gives focus to whatever is enabled and first in the
    # traversal order -- during a run that is the load button, so a Space or
    # Return meant for anything else pops the file chooser.
    run_btn.focus_set()

    win.mainloop()
    return result


# =============================================================================
#  ENTRY POINTS
# =============================================================================
def createScene(root_node):
    """
    runSofa entry point.

    runSofa calls this once, on the main thread, before starting its own GUI
    loop -- so the dialog and the batch solve can run right here, and the node
    we are handed can be filled with the finished replay:

        runSofa opens -> Tk dialog -> solve with progress -> Show in viewer
                      -> runSofa's viewport plays the recording

    An earlier version only printed "use python instead" and returned the node
    untouched, which is what produced an empty viewport and

        "An animation loop is required, but has not been found."

    Every branch below returns a root that carries an animation loop.
    """
    try:
        result = run_dialog(under_runsofa=True)
    except Exception:
        return populate_placeholder_scene(
            root_node,
            'The input dialog could not start:' + NL
            + traceback.format_exc() + NL
            + 'If tkinter is unavailable here, run the solve standalone:' + NL
            + '  python "ctr_two_tubes_nr_offline.py"')

    recording = result.get('recording')
    if not result.get('play') or recording is None or recording.n_frames == 0:
        return populate_placeholder_scene(
            root_node,
            'No recording to display -- the dialog closed without pressing '
            '"Show in viewer".' + NL
            + 'Reload this scene in runSofa to solve again, or use '
              '"Load recording..." to open a saved .npz.')

    print('[replay] ' + str(recording.n_frames)
          + " frames in runSofa's viewport; the recording loops. "
            'Press Animate to start.')
    return populate_replay_scene(root_node, recording)


def main():
    """Standalone entry point: python ctr_two_tubes_nr_offline.py [run.npz]"""
    if len(sys.argv) > 1 and sys.argv[1].endswith('.npz'):
        # Replay a previously saved run without solving anything.
        play(Recording.load(sys.argv[1]))
        return
    result = run_dialog(under_runsofa=False)
    # Tk is gone; the GL viewer can now own the main thread.
    if result.get('play') and result.get('recording') is not None:
        play(result['recording'])


if __name__ == '__main__':
    main()
