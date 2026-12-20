import CMuJoCo
import Foundation

extension EnvironmentInstance {
    /// Maps the delayed action in slot `appliedSlot` of the action history to PD targets through the low-pass filter
    /// and the configured mapping, and writes them to the controls.
    func setMuscleTargets(appliedSlot: Int) {
        let natural = settings.natural
        let scale = configuration.actionScale
        let mapping = natural.muscle?.actionMapping ?? .towardLimits
        let ctrl = data.ctrl
        for (i, joint) in topology.actuatedJoints.enumerated() {
            var a = Double(actionHistory[appliedSlot + i])
            if let alpha = natural.lowPassAlpha {
                motion.filteredActions[i] += alpha * (a - motion.filteredActions[i])
                a = motion.filteredActions[i]
            }
            let home = joint.defaultPosition
            let target: Double
            switch mapping {
            case .towardLimits:
                target = a >= 0 ? home + scale * a * (joint.upper - home) : home + scale * a * (home - joint.lower)
            case .rangeOfMotion:
                target = min(max(home + scale * a * 0.5 * (joint.upper - joint.lower), joint.lower), joint.upper)
            }
            motion.targets[i] = target
            ctrl[i] = target
        }
    }

    /// Before a physics step: clamps each control so the position servo's force,
    /// `kp (ctrl - length) - kv velocity`, stays within the torque–speed bounds at the joint's current speed.
    ///
    /// The limit is applied by clamping the control, not by rewriting `actuator_forcerange`: the model holds the
    /// domain-randomised gains and is meant to be read-only while stepping (it is per-environment today, but a shared
    /// model must not be written from worker threads), while `ctrl` belongs to this environment's own data. The
    /// clamp is exact for the servo's force law at the start of the physics step; MuJoCo's implicit damping and a
    /// `ctrlrange` (which MuJoCo applies afterwards) can move the final force slightly.
    func applyMuscleControl() {
        let natural = settings.natural
        guard let muscle = natural.muscle, muscle.torqueSpeedLimit else { return }
        let m = model.pointer.pointee, d = data.pointer
        for (i, joint) in topology.actuatedJoints.enumerated() {
            let kp = m.actuator_gainprm[Int(mjNGAIN) * i]
            let kv = -m.actuator_biasprm[Int(mjNBIAS) * i + 2]
            let bounds = MotionMath.torqueBounds(speed: d.pointee.qvel[joint.dofAddress], maximumSpeed: natural.maximumSpeed[i],
                                                 peakPositive: natural.peakPositive[i],
                                                 peakNegative: natural.peakNegative[i])
            d.pointee.ctrl[i] = MotionMath.boundedControl(target: motion.targets[i], position: d.pointee.actuator_length[i],
                                                  velocity: d.pointee.actuator_velocity[i], kp: kp, kv: kv, bounds: bounds)
        }
    }
}
