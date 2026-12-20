import CMuJoCo
import Foundation

extension EnvironmentInstance {
    /// Computes the natural-motion reward terms (raw, unweighted) into `rawTerms[RewardTerm.legacyCount...]`, in
    /// `RewardTerm.allCases` order. Terms with zero weight are left at zero and cost nothing. Runs after the legacy
    /// terms, so the foot contacts and air times are current.
    func computeMotionTerms(root: RootKinematics, velocityWorld: SIMD3<Double>) {
        let natural = settings.natural, on = natural.on, shaping = natural.shaping
        let d = data.pointer
        let g = settings.gravity, dt = settings.controlTimestep
        let legLength = natural.legLength, speedScale = natural.speedScale
        var cot = 0.0, actionAcceleration = 0.0, jointAcceleration = 0.0, clearance = 0.0, scuff = 0.0
        var slip = 0.0, impact = 0.0, angularMomentum = 0.0, stability = 0.0, symmetry = 0.0, flight = 0.0
        var phaseContact = 0.0

        if on.costOfTransport {
            var power = 0.0
            for joint in topology.actuatedJoints {
                power += max(0, d.pointee.actuator_force[joint.forceAddress] * d.pointee.qvel[joint.dofAddress])
            }
            let speed = (velocityWorld.x * velocityWorld.x + velocityWorld.y * velocityWorld.y).squareRoot()
            cot = -MotionMath.costOfTransport(positivePower: power, weight: natural.weight, speed: speed,
                                              minimumSpeed: shaping.costOfTransportMinimumSpeed * speedScale)
        }

        if on.actionAcceleration {
            var sum = 0.0
            for i in 0..<actionCount {
                let jerk = Double(actionHistory[i]) - 2 * Double(actionHistory[actionCount + i])
                    + Double(actionHistory[2 * actionCount + i])
                sum += jerk * jerk
            }
            actionAcceleration = -sum / Double(actionCount)
        }

        if on.jointAcceleration {
            var sum = 0.0
            let scale = legLength / (g * dt)
            for (i, joint) in topology.actuatedJoints.enumerated() {
                let qdot = d.pointee.qvel[joint.dofAddress]
                let normalized = (qdot - motion.previousJointVelocity[i]) * scale
                sum += normalized * normalized
                motion.previousJointVelocity[i] = qdot
            }
            jointAcceleration = -sum / Double(actionCount)
        }

        let commandSpeed = (command.x * command.x + command.y * command.y).squareRoot()
        if on.needsFeet {
            let standing = command == .zero
            let timing = natural.clock ?? BipedEnvironmentConfiguration.GaitClock()
            let frequency = standing ? 0 : MotionMath.strideFrequency(speed: commandSpeed, legLength: legLength,
                                                                      gravity: g, clock: timing)
            let stance = standing ? 1 : MotionMath.stanceFraction(speed: commandSpeed, legLength: legLength,
                                                                  gravity: g, clock: timing)
            let swingSeconds = frequency > 0 ? (1 - stance) / frequency : 0
            let scuffLimit = shaping.scuffHeight * natural.clearanceTarget
            let clearanceWidth = shaping.swingClearanceWidth * natural.clearanceTarget
            let usePhase = natural.measuresFootLoads
            let now = Double(stepCount) * dt
            var anyContact = false, touchdown = false
            for f in 0..<footCount {
                let foot = topology.footBodies[f]
                data.bodyVelocity(foot, local: false, into: velocity)
                let planar = (velocity[3] * velocity[3] + velocity[4] * velocity[4]).squareRoot() / speedScale
                let verticalSpeed = velocity[5]
                let height = d.pointee.xpos[3 * foot + 2] - natural.footRestHeight[f]
                let contact = footInContact[f]
                if contact {
                    anyContact = true
                    slip += planar
                    if !motion.footWasInContact[f] {
                        let v = min(0, motion.footPreviousVerticalSpeed[f]) / speedScale
                        impact += v * v
                        if footCount == 2 {
                            let other = motion.footLastTouchdown[1 - f]
                            if other >= 0 { motion.footStepDuration[f] = now - other }
                            touchdown = true
                        }
                        motion.footLastTouchdown[f] = now
                    }
                } else {
                    if !standing {
                        let progress: Double
                        if natural.clock != nil {
                            progress = MotionMath.swingProgress(phase: footPhase(f), stance: stance) ?? 0
                        } else {
                            progress = swingSeconds > 0 ? footAirTime[f] / swingSeconds : 0
                        }
                        clearance += MotionMath.midSwingWeight(progress: progress)
                            * MotionMath.clearanceKernel(height: height, target: natural.clearanceTarget,
                                                         width: clearanceWidth)
                    }
                    scuff += MotionMath.lowness(height: height, limit: scuffLimit) * planar
                }
                if usePhase {
                    phaseContact += MotionMath.phaseContact(stanceWeight: footStanceWeight(f),
                                                            load: motion.footLoad[f] / (0.5 * natural.weight))
                }
                motion.footWasInContact[f] = contact
                motion.footPreviousVerticalSpeed[f] = verticalSpeed
            }
            // Terms are accumulated together; report only those switched on.
            let feet = Double(footCount)
            clearance = on.swingFootClearance ? clearance / feet : 0
            scuff = on.footScuff ? -scuff / feet : 0
            slip = on.footContactSlip ? -slip / feet : 0
            impact = on.footImpact ? -impact / feet : 0
            phaseContact /= feet
            if on.stepTimingSymmetry, touchdown, !standing, motion.footStepDuration[0] > 0, motion.footStepDuration[1] > 0 {
                symmetry = -MotionMath.timingAsymmetry(motion.footStepDuration[0], motion.footStepDuration[1])
            }
            let walking = MotionMath.froude(speed: commandSpeed, legLength: legLength, gravity: g)
                < shaping.walkingFroudeLimit
            if on.doubleFlight, !anyContact, walking { flight = -1 }
        }

        if on.angularMomentum {
            mj_subtreeVel(model.pointer, data.pointer)
            let h = d.pointee.subtree_angmom + 3 * topology.freeBody
            let scale = natural.weight / g * legLength * speedScale
            angularMomentum = -(h[0] * h[0] + h[1] * h[1] + shaping.verticalAngularMomentumWeight * h[2] * h[2])
                / (scale * scale)
        }

        if on.upperBodyStability {
            data.bodyVelocity(natural.upBody, local: false, into: velocity)
            let v = SIMD3(velocity[3], velocity[4], velocity[5])
            let a = (v - motion.previousUpVelocity) / dt
            motion.previousUpVelocity = v
            let r = d.pointee.xmat + 9 * natural.upBody, axis = natural.upAxis
            let upZ = r[6] * axis.x + r[7] * axis.y + r[8] * axis.z
            stability = -(a * a).sum() / (g * g) - shaping.stabilityTiltWeight * (1 - upZ)
        }

        // Same order as `RewardTerm.allCases` from `costOfTransport`.
        let base = RewardTerm.legacyCount
        rawTerms[base] = cot; rawTerms[base + 1] = actionAcceleration; rawTerms[base + 2] = jointAcceleration
        rawTerms[base + 3] = clearance; rawTerms[base + 4] = scuff; rawTerms[base + 5] = slip
        rawTerms[base + 6] = impact; rawTerms[base + 7] = angularMomentum; rawTerms[base + 8] = stability
        rawTerms[base + 9] = symmetry; rawTerms[base + 10] = flight; rawTerms[base + 11] = phaseContact
    }

    /// Sums the normal contact force between each foot and the ground into `motion.footLoad`. Call it right after
    /// `mj_step2`, while `efc_force` still matches the contact list; after `mj_step1` the constraint rows are rebuilt
    /// and their forces are not yet solved.
    func measureFootLoads() {
        for f in 0..<footCount { motion.footLoad[f] = 0 }
        for (index, contact) in data.contacts.enumerated() {
            let (a, b) = (Int(contact.geom.0), Int(contact.geom.1))
            guard a >= 0, b >= 0 else { continue }
            var foot = -1
            if topology.geomIsGround[a] { foot = topology.geomFoot[b] } else if topology.geomIsGround[b] { foot = topology.geomFoot[a] }
            guard foot >= 0 else { continue }
            mj_contactForce(model.pointer, data.pointer, Int32(index), contactForce)
            motion.footLoad[foot] += abs(contactForce[0])
        }
    }
}
