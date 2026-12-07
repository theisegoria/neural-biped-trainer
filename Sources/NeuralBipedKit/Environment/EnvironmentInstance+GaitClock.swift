import Foundation

extension EnvironmentInstance {
    /// Resets the natural-motion state for a new episode: a fresh (optionally random) clock phase, a filter at rest
    /// on the default pose, and the current velocities as the "previous" ones.
    func beginMotionEpisode() {
        let natural = settings.natural
        if let clock = natural.clock {
            motion.phase = clock.randomizePhaseAtReset ? Double.random(in: 0..<1, using: &generator) : 0
            updateGaitTiming()
        }
        let d = data.pointer.pointee
        for (i, joint) in topology.actuatedJoints.enumerated() {
            motion.filteredActions[i] = 0
            motion.targets[i] = joint.defaultPosition
            motion.previousJointVelocity[i] = d.qvel[joint.dofAddress]
        }
        data.bodyVelocity(natural.upBody, local: false, into: velocity)
        motion.previousUpVelocity = SIMD3(velocity[3], velocity[4], velocity[5])
        for f in 0..<footCount {
            data.bodyVelocity(topology.footBodies[f], local: false, into: velocity)
            motion.footPreviousVerticalSpeed[f] = velocity[5]
            motion.footWasInContact[f] = footInContact[f]
            motion.footLastTouchdown[f] = -1
            motion.footStepDuration[f] = 0
            motion.footLoad[f] = 0
        }
    }

    /// Sets the stride frequency and stance fraction from the current command; a stand command (exactly zero)
    /// freezes the clock with every foot in stance.
    func updateGaitTiming() {
        let natural = settings.natural
        guard let clock = natural.clock else { return }
        motion.standing = command == .zero
        if motion.standing {
            motion.strideFrequency = 0
            motion.stanceFraction = 1
        } else {
            let speed = (command.x * command.x + command.y * command.y).squareRoot()
            motion.strideFrequency = MotionMath.strideFrequency(speed: speed, legLength: natural.legLength,
                                                                gravity: settings.gravity, clock: clock)
            motion.stanceFraction = MotionMath.stanceFraction(speed: speed, legLength: natural.legLength,
                                                              gravity: settings.gravity, clock: clock)
        }
    }

    /// Advances the clock by one control step at the current command's stride frequency.
    func advanceGaitClock() {
        updateGaitTiming()
        guard !motion.standing else { return }
        motion.phase = MotionMath.wrap(motion.phase + motion.strideFrequency * settings.controlTimestep)
    }

    /// Foot `f`'s phase: the clock shifted by `f / footCount` cycles.
    func footPhase(_ f: Int) -> Double {
        MotionMath.wrap(motion.phase + Double(f) / Double(footCount))
    }

    /// Foot `f`'s smooth stance weight under the clock (1 on a stand command).
    func footStanceWeight(_ f: Int) -> Double {
        guard let clock = settings.natural.clock, !motion.standing else { return 1 }
        return MotionMath.stanceWeight(phase: footPhase(f), stance: motion.stanceFraction, edge: clock.edgeWidth)
    }
}
