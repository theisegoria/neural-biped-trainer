import CMuJoCo
import Foundation

/// What one environment step produced.
struct StepOutcome {
    var reward: Float
    var terminated: Bool
    var truncated: Bool
}

/// The root body's pose and velocity for one step, in the forms rewards and observations need.
struct RootKinematics {
    /// Rows of the root's rotation matrix (local to world).
    var row0, row1, row2: SIMD3<Double>
    var position: SIMD3<Double>
    var linearVelocityLocal: SIMD3<Double>
    var angularVelocityLocal: SIMD3<Double>

    func toWorld(_ v: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3((row0 * v).sum(), (row1 * v).sum(), (row2 * v).sum())
    }
}

/// One environment: its own model copy, simulation data, random stream and episode state. Owned by
/// `BipedVectorEnvironment` and touched by one thread at a time.
final class EnvironmentInstance {
    let settings: EnvironmentSettings
    let model: MuJoCoModel
    let data: MuJoCoData
    var generator = SeededGenerator(seed: 0)

    var topology: CharacterTopology { settings.topology }
    var configuration: BipedEnvironmentConfiguration { settings.configuration }
    let actionCount: Int
    let footCount: Int
    let velocity = UnsafeMutablePointer<Double>.allocate(capacity: 6)
    /// Scratch for `mj_contactForce`.
    let contactForce = UnsafeMutablePointer<Double>.allocate(capacity: 6)

    // Episode state.
    private(set) var command = SIMD3<Double>.zero
    var stepCount = 0
    /// Steps the current episode is credited towards its time limit before it starts. Zero except for a staggered
    /// first episode; cleared when any episode begins.
    var timeLimitLead = 0
    private var commandCountdown = 0
    private var pushCountdown = 0
    private var outsidePush = SIMD3<Double>.zero
    private var outsidePushRemaining = 0

    func push(_ force: SIMD3<Double>) {
        outsidePush = force
        outsidePushRemaining = max(1, Int((0.2 / settings.controlTimestep).rounded()))
    }

    private var pushRemaining = 0
    private var pushForce = SIMD2<Double>.zero
    private var delaySteps = 0
    /// Whether the last physics step had assist forces in `xfrc_applied` that must be cleared.
    private var assistApplied = false
    /// The last three actions: slot k (`k * actionCount ..< (k + 1) * actionCount`) is the action from k steps ago.
    var actionHistory: [Float]
    var footInContact: [Bool]
    var footAirTime: [Double]
    /// Natural-motion state (gait clock, action filter, previous velocities); untouched when inactive.
    var motion: MotionState

    // Reward bookkeeping, in `RewardTerm.allCases` order.
    var rawTerms: [Double]
    private(set) var lastRewardTerms: [Double]
    private(set) var episodeRewardTermSums: [Double]
    private(set) var completedRewardTermSums: [Double]
    private(set) var completedLength = 0
    private(set) var completedTerminated = false
    private(set) var hasCompletedEpisode = false
    private(set) var instabilityCount = 0

    init(settings: EnvironmentSettings, original: MuJoCoModel) throws {
        self.settings = settings
        model = try original.copy()
        data = try MuJoCoData(model: model)
        actionCount = settings.topology.actuatedJoints.count
        footCount = settings.topology.footBodies.count
        actionHistory = .init(repeating: 0, count: 3 * actionCount)
        footInContact = .init(repeating: false, count: footCount)
        footAirTime = .init(repeating: 0, count: footCount)
        motion = MotionState(actionCount: settings.natural.isActive ? actionCount : 0,
                             footCount: settings.natural.isActive ? footCount : 0)
        let terms = RewardTerm.allCases.count
        lastRewardTerms = .init(repeating: 0, count: terms)
        rawTerms = lastRewardTerms
        episodeRewardTermSums = lastRewardTerms
        completedRewardTermSums = lastRewardTerms
    }

    deinit {
        velocity.deallocate()
        contactForce.deallocate()
    }

    // MARK: Episodes

    /// A directional crossing lies along +x. Keep a little seeded variation
    /// within its approach lane, respecting any smaller requested reset noise.
    /// Level and legacy rough scenes retain the full heading distribution.
    private var headingNoise: Double {
        let yaw = configuration.resetNoise.yaw
        return configuration.terrain?.kind == nil ? yaw : min(yaw, 0.1)
    }

    /// Starts a new episode: randomises the model, then starts from `state` if given, else from the default pose with
    /// seeded noise, placed on the ground.
    func beginEpisode(from state: PhysicsState?) {
        if let randomizer = settings.randomizer { randomizer.apply(to: model, data: data, using: &generator) }
        data.reset()
        let qpos = data.qpos, qvel = data.qvel
        if let state {
            for i in qpos.indices { qpos[i] = state.qpos[i] }
            for i in qvel.indices { qvel[i] = state.qvel[i] }
        } else if let start = settings.referenceStart, Double.random(in: 0..<1, using: &generator) < start.probability {
            start.apply(qpos: qpos, qvel: qvel, topology: topology, yawNoise: headingNoise, using: &generator)
        } else {
            applyResetNoise(qpos: qpos, qvel: qvel)
        }
        data.forward()
        if state == nil {
            qpos[topology.freeQposAddress + 2] -= lowestCharacterPoint()
            data.forward()
        }
        data.clearWarnings()
        data.time = 0

        stepCount = 0
        timeLimitLead = 0
        sampleCommand()
        delaySteps = Int.random(in: configuration.actionDelaySteps, using: &generator)
        pushRemaining = 0
        outsidePushRemaining = 0
        assistApplied = false
        if pushesEnabled { pushCountdown = drawPushInterval() }
        for i in actionHistory.indices { actionHistory[i] = 0 }
        updateFootContacts()
        for f in 0..<footCount { footAirTime[f] = 0 }
        for t in episodeRewardTermSums.indices {
            episodeRewardTermSums[t] = 0
            lastRewardTerms[t] = 0
        }
        if settings.natural.isActive { beginMotionEpisode() }
    }

    private func applyResetNoise(qpos: UnsafeMutableBufferPointer<Double>, qvel: UnsafeMutableBufferPointer<Double>) {
        let noise = configuration.resetNoise
        let spread = headingNoise
        let yaw = spread > 0 ? Double.random(in: -spread...spread, using: &generator) : 0
        let a = topology.freeQposAddress + 3
        let (c, s) = (cos(yaw / 2), sin(yaw / 2))
        let (w, x, y, z) = (qpos[a], qpos[a + 1], qpos[a + 2], qpos[a + 3])
        // (c, 0, 0, s) ⊗ (w, x, y, z): a rotation about world z applied after the default orientation.
        qpos[a] = c * w - s * z
        qpos[a + 1] = c * x - s * y
        qpos[a + 2] = c * y + s * x
        qpos[a + 3] = c * z + s * w
        for joint in topology.observedJoints {
            if noise.jointPosition > 0 {
                var q = qpos[joint.qposAddress] + Double.random(in: -noise.jointPosition...noise.jointPosition,
                                                                 using: &generator)
                if joint.limited { q = min(max(q, joint.lower), joint.upper) }
                qpos[joint.qposAddress] = q
            }
            if noise.jointVelocity > 0 {
                qvel[joint.dofAddress] = Double.random(in: -noise.jointVelocity...noise.jointVelocity, using: &generator)
            }
        }
    }

    /// Height of the character's lowest collision point above the local ground, from the geoms' bounding
    /// boxes in the current pose.
    private func lowestCharacterPoint() -> Double {
        let m = model.pointer.pointee, d = data.pointer
        var lowest = Double.infinity
        for geom in topology.characterCollisionGeoms {
            let box = m.geom_aabb + 6 * geom, r = d.pointee.geom_xmat + 9 * geom
            let center = d.pointee.geom_xpos[3 * geom + 2] + r[6] * box[0] + r[7] * box[1] + r[8] * box[2]
            let extent = abs(r[6]) * box[3] + abs(r[7]) * box[4] + abs(r[8]) * box[5]
            let z = groundHeight(x: d.pointee.geom_xpos[3 * geom], y: d.pointee.geom_xpos[3 * geom + 1])
            lowest = min(lowest, center - extent - z)
        }
        return lowest.isFinite ? lowest : 0
    }

    private func sampleCommand() {
        let commands = configuration.commands
        if Double.random(in: 0..<1, using: &generator) < commands.standingProbability {
            command = .zero
        } else {
            command = SIMD3(Double.random(in: commands.forwardVelocity, using: &generator),
                            Double.random(in: commands.lateralVelocity, using: &generator),
                            Double.random(in: commands.yawRate, using: &generator))
        }
        commandCountdown = settings.commandResampleSteps
    }

    /// Evaluation supplies a fixed command schedule. Keep the same oscillator phase across
    /// changes. The next step advances it at the new speed before measuring foot contacts.
    func setEvaluationCommand(_ value: SIMD3<Double>) {
        command = value
    }

    var pushesEnabled: Bool { configuration.pushes.forceNewtons.upperBound > 0 }

    private func drawPushInterval() -> Int {
        settings.controlSteps(Double.random(in: configuration.pushes.intervalSeconds, using: &generator))
    }

    // MARK: Stepping

    /// Advances one control step with `action` (one value per actuator) and writes the next observation. When the
    /// episode ends, the ending observation goes to `finalObservation` and a new episode begins.
    func step(action: UnsafePointer<Float>, assistStrength: Double,
              observation: UnsafeMutablePointer<Float>, finalObservation: UnsafeMutablePointer<Float>) -> StepOutcome {
        // Shift the action history and apply the delayed action as PD targets.
        for k in stride(from: 2, to: 0, by: -1) {
            for i in 0..<actionCount { actionHistory[k * actionCount + i] = actionHistory[(k - 1) * actionCount + i] }
        }
        for i in 0..<actionCount {
            let a = action[i]
            actionHistory[i] = a.isFinite ? min(max(a, -1), 1) : 0
        }
        // Both target mappings send zero to the default pose. PPO retains its full action distribution.
        for index in settings.lockedActuators { actionHistory[index] = 0 }
        let ctrl = data.ctrl
        let scale = configuration.actionScale
        let applied = delaySteps * actionCount
        if settings.natural.muscle != nil {
            setMuscleTargets(appliedSlot: applied)
        } else {
            for (i, joint) in topology.actuatedJoints.enumerated() {
                let a = Double(actionHistory[applied + i])
                let home = joint.defaultPosition
                ctrl[i] = a >= 0 ? home + scale * a * (joint.upper - home) : home + scale * a * (home - joint.lower)
            }
        }

        commandCountdown -= 1
        if commandCountdown <= 0 { sampleCommand() }
        if settings.natural.clock != nil { advanceGaitClock() }
        if pushesEnabled {
            pushCountdown -= 1
            if pushCountdown <= 0 {
                let magnitude = Double.random(in: configuration.pushes.forceNewtons, using: &generator)
                let angle = Double.random(in: 0..<(2 * .pi), using: &generator)
                pushForce = SIMD2(cos(angle), sin(angle)) * magnitude
                pushRemaining = settings.pushDurationSteps
                pushCountdown = drawPushInterval()
            }
        }
        let pushing = pushRemaining > 0
        if pushing { pushRemaining -= 1 }

        let manualForce = outsidePushRemaining > 0 ? outsidePush : .zero
        if outsidePushRemaining > 0 { outsidePushRemaining -= 1 }
        let force = manualForce + (pushing ? SIMD3(pushForce.x, pushForce.y, 0) : .zero)
        let decimation = configuration.controlDecimation
        for substep in 0..<decimation {
            applyExternalForces(push: force, assistStrength: assistStrength)
            if settings.natural.muscle != nil { applyMuscleControl() }
            data.step2()
            if substep == decimation - 1, settings.natural.measuresFootLoads { measureFootLoads() }
            data.step1()
        }
        stepCount += 1

        if data.hasInstabilityWarning || !data.hasFiniteState {
            instabilityCount += 1
            for i in 0..<settings.layout.count { finalObservation[i] = observation[i] }
            for t in lastRewardTerms.indices { lastRewardTerms[t] = 0 }
            completeEpisode(terminated: false)
            beginEpisode(from: nil)
            writeObservation(observation, root: rootKinematics())
            return StepOutcome(reward: 0, terminated: false, truncated: true)
        }

        let root = rootKinematics()
        let fell = relativeHeight(root) < configuration.termination.minimumHeightFraction * topology.nominalHeight
            || (root.row2 * topology.upAxis).sum() < configuration.termination.minimumUprightness
        let reward = computeReward(root: root, fell: fell)
        let truncated = !fell && stepCount + timeLimitLead >= settings.episodeSteps

        writeObservation(observation, root: root)
        guard fell || truncated else { return StepOutcome(reward: reward, terminated: false, truncated: false) }
        for i in 0..<settings.layout.count { finalObservation[i] = observation[i] }
        completeEpisode(terminated: fell)
        beginEpisode(from: nil)
        writeObservation(observation, root: rootKinematics())
        return StepOutcome(reward: reward, terminated: fell, truncated: truncated)
    }

    private func completeEpisode(terminated: Bool) {
        for t in episodeRewardTermSums.indices { completedRewardTermSums[t] = episodeRewardTermSums[t] }
        completedLength = stepCount
        completedTerminated = terminated
        hasCompletedEpisode = true
    }

    /// Writes the push (on the root) and the balance assist (on every character body) into the applied forces.
    /// With no push and zero assist every entry this writes is exactly zero.
    ///
    /// The assist is an acceleration field, not a torque on one body: each body gets `m (α × r + a_z ẑ)`, where `r`
    /// is its offset from the character's centre of mass, `α` a critically damped 1 Hz correction of the root's tilt
    /// (roll and pitch only) and `a_z` one of its height (upward only, at most g). Scaling by each body's own mass
    /// keeps the explicit spring stable however light the root body is.
    private func applyExternalForces(push: SIMD3<Double>, assistStrength: Double) {
        let d = data.pointer
        let xfrc: UnsafeMutablePointer<Double> = d.pointee.xfrc_applied
        if assistStrength > 0 {
            let omega = 2 * Double.pi
            let r = d.pointee.xmat + 9 * topology.rootBody
            let up = topology.upAxis
            let upWorld = SIMD3(r[0] * up.x + r[1] * up.y + r[2] * up.z, r[3] * up.x + r[4] * up.y + r[5] * up.z,
                                r[6] * up.x + r[7] * up.y + r[8] * up.z)
            let tilt = SIMD3(upWorld.y, -upWorld.x, 0) // upWorld × ẑ
            data.bodyVelocity(topology.rootBody, local: false, into: velocity)
            let spin = SIMD3(velocity[0], velocity[1], 0) // yaw is left to the policy
            let alpha = assistStrength * (omega * omega * tilt - 2 * omega * spin)
            let base = 3 * topology.rootBody
            let height = d.pointee.xpos[base + 2] - groundHeight(x: d.pointee.xpos[base], y: d.pointee.xpos[base+1])
            let rise = omega * omega * (topology.nominalHeight - height) - 2 * omega * velocity[5]
            let lift = assistStrength * min(max(rise, 0), settings.gravity)
            let com = d.pointee.subtree_com + 3 * topology.freeBody
            let center = SIMD3(com[0], com[1], com[2])
            let mass: UnsafeMutablePointer<Double> = model.pointer.pointee.body_mass
            for body in topology.characterBodies {
                let p = d.pointee.xipos + 3 * body
                let offset = SIMD3(p[0], p[1], p[2]) - center
                let acceleration = SIMD3(alpha.y * offset.z - alpha.z * offset.y,
                                         alpha.z * offset.x - alpha.x * offset.z,
                                         alpha.x * offset.y - alpha.y * offset.x + lift)
                let force = mass[body] * acceleration
                let wrench = xfrc + 6 * body
                wrench[0] = force.x; wrench[1] = force.y; wrench[2] = force.z
                wrench[3] = 0; wrench[4] = 0; wrench[5] = 0
            }
            assistApplied = true
        } else if assistApplied {
            for body in topology.characterBodies {
                for k in 0..<6 { xfrc[6 * body + k] = 0 }
            }
            assistApplied = false
        }
        let root = xfrc + 6 * topology.rootBody
        if assistStrength > 0 {
            root[0] += push.x
            root[1] += push.y
            root[2] += push.z
        } else {
            root[0] = push.x; root[1] = push.y; root[2] = push.z
            root[3] = 0; root[4] = 0; root[5] = 0
        }
    }

    func rootKinematics() -> RootKinematics {
        let d = data.pointer, body = topology.rootBody
        let r = d.pointee.xmat + 9 * body, p = d.pointee.xpos + 3 * body
        data.bodyVelocity(body, local: true, into: velocity)
        return RootKinematics(row0: SIMD3(r[0], r[1], r[2]), row1: SIMD3(r[3], r[4], r[5]), row2: SIMD3(r[6], r[7], r[8]),
                              position: SIMD3(p[0], p[1], p[2]),
                              linearVelocityLocal: SIMD3(velocity[3], velocity[4], velocity[5]),
                              angularVelocityLocal: SIMD3(velocity[0], velocity[1], velocity[2]))
    }

    func groundHeight(x: Double, y: Double) -> Double {
        settings.surface?.height(x: x, y: y) ?? 0
    }

    func relativeHeight(_ root: RootKinematics) -> Double {
        root.position.z - groundHeight(x: root.position.x, y: root.position.y)
    }

    /// MuJoCo's first frame axis points from geom 0 to geom 1. Require an upward
    /// force on the foot. Brushing a vertical riser is not a planted step.
    func supportingFoot(_ contact: mjContact) -> (foot: Int, geom: Int)? {
        let a = Int(contact.geom.0), b = Int(contact.geom.1)
        guard a >= 0, b >= 0 else { return nil }
        if topology.geomIsGround[a], topology.geomFoot[b] >= 0, contact.frame.2 > 0.5 {
            return (topology.geomFoot[b], b)
        }
        if topology.geomIsGround[b], topology.geomFoot[a] >= 0, contact.frame.2 < -0.5 {
            return (topology.geomFoot[a], a)
        }
        return nil
    }

    func updateFootContacts() {
        for f in 0..<footCount { footInContact[f] = false }
        for contact in data.contacts {
            if let support = supportingFoot(contact) { footInContact[support.foot] = true }
        }
    }

    // MARK: Reward

    private func computeReward(root: RootKinematics, fell: Bool) -> Float {
        let shaping = configuration.rewardShaping
        let d = data.pointer
        let sigma2 = shaping.trackingSigma * shaping.trackingSigma

        let velocityWorld = root.toWorld(root.linearVelocityLocal)
        let forwardWorld = root.toWorld(topology.forwardAxis)
        var heading = SIMD2(forwardWorld.x, forwardWorld.y)
        let headingLength = (heading * heading).sum().squareRoot()
        heading = headingLength > 1e-6 ? heading / headingLength : SIMD2(1, 0)
        let forwardSpeed = velocityWorld.x * heading.x + velocityWorld.y * heading.y
        let lateralSpeed = -velocityWorld.x * heading.y + velocityWorld.y * heading.x
        let yawRate = (root.row2 * root.angularVelocityLocal).sum()

        var values = (linear: 0.0, yaw: 0.0, upright: 0.0, height: 0.0, alive: 0.0, actionRate: 0.0,
                      jointLimit: 0.0, energy: 0.0, slip: 0.0, airTime: 0.0)
        let ex = forwardSpeed - command.x, ey = lateralSpeed - command.y
        values.linear = exp(-(ex * ex + ey * ey) / sigma2)
        // Matching a stride can only scale the existing tracking score. Idle poses,
        // turns in place, lateral steps and reverse motion keep their original task.
        if let guide = settings.reference, command.x >= 0.15, command.x > abs(command.y) {
            values.linear *= guide.multiplier(data)
        }
        values.yaw = exp(-(yawRate - command.z) * (yawRate - command.z) / sigma2)
        values.upright = (root.row2 * topology.upAxis).sum()
        let dz = (relativeHeight(root) - topology.nominalHeight) / (shaping.heightSigmaFraction * topology.nominalHeight)
        values.height = exp(-dz * dz)
        values.alive = fell ? 0 : 1

        var rate = 0.0
        for i in 0..<actionCount {
            let delta = Double(actionHistory[i] - actionHistory[actionCount + i])
            rate += delta * delta
        }
        values.actionRate = -rate / Double(actionCount)

        var limit = 0.0, limited = 0
        let soft = shaping.softJointLimit
        for joint in topology.observedJoints where joint.limited {
            let normalized = normalizedPosition(joint, d.pointee.qpos[joint.qposAddress])
            limit += max(0, abs(normalized) - soft) / (1 - soft)
            limited += 1
        }
        values.jointLimit = limited > 0 ? -limit / Double(limited) : 0

        var power = 0.0
        for joint in topology.actuatedJoints {
            power += abs(d.pointee.actuator_force[joint.forceAddress] * d.pointee.qvel[joint.dofAddress])
        }
        values.energy = -power / (topology.totalMass * settings.gravity)

        updateFootContacts()
        let dt = settings.controlTimestep
        let commandSpeed = (command.x * command.x + command.y * command.y).squareRoot()
        var slip = 0.0, air = 0.0
        for f in 0..<footCount {
            if footInContact[f] {
                data.bodyVelocity(topology.footBodies[f], local: false, into: velocity)
                slip += velocity[3] * velocity[3] + velocity[4] * velocity[4]
            }
            if footInContact[f] {
                if footAirTime[f] > 0 { air += footAirTime[f] - shaping.airTimeTarget }
                footAirTime[f] = 0
            } else {
                footAirTime[f] += dt
            }
        }
        values.slip = -slip
        values.airTime = commandSpeed > shaping.airTimeMinimumCommand ? air : 0

        // Same order as `RewardTerm.allCases`.
        rawTerms[0] = values.linear; rawTerms[1] = values.yaw; rawTerms[2] = values.upright
        rawTerms[3] = values.height; rawTerms[4] = values.alive; rawTerms[5] = values.actionRate
        rawTerms[6] = values.jointLimit; rawTerms[7] = values.energy; rawTerms[8] = values.slip
        rawTerms[9] = values.airTime
        let termCount = settings.natural.isActive ? rawTerms.count : RewardTerm.legacyCount
        if settings.natural.isActive { computeMotionTerms(root: root, velocityWorld: velocityWorld) }
        var total = 0.0
        for t in 0..<termCount {
            let weighted = settings.weights[t] * rawTerms[t]
            lastRewardTerms[t] = weighted
            episodeRewardTermSums[t] += weighted
            total += weighted
        }
        return Float(total)
    }

    private func normalizedPosition(_ joint: CharacterTopology.ObservedJoint, _ q: Double) -> Double {
        guard joint.limited, joint.upper > joint.lower else { return q }
        return 2 * (q - 0.5 * (joint.lower + joint.upper)) / (joint.upper - joint.lower)
    }

    // MARK: Observation

    func writeObservation(_ o: UnsafeMutablePointer<Float>, root: RootKinematics) {
        let noise = configuration.observation
        let d = data.pointer
        var index = 0
        func put(_ value: Double, _ sigma: Double) {
            o[index] = Float(sigma > 0 ? value + sigma * Double(generator.nextGaussian()) : value)
            index += 1
        }
        // World down (0, 0, -1) in the root frame is minus the third row of the rotation.
        for k in 0..<3 { put(-root.row2[k], noise.gravityNoise) }
        for k in 0..<3 { put(root.linearVelocityLocal[k], noise.linearVelocityNoise) }
        for k in 0..<3 { put(root.angularVelocityLocal[k], noise.angularVelocityNoise) }
        put(relativeHeight(root) - topology.nominalHeight, noise.heightNoise)
        for joint in topology.observedJoints {
            put(normalizedPosition(joint, d.pointee.qpos[joint.qposAddress]), noise.jointPositionNoise)
        }
        let velocityScale = noise.jointVelocityScale
        for joint in topology.observedJoints {
            put(velocityScale * d.pointee.qvel[joint.dofAddress], noise.jointVelocityNoise)
        }
        for i in 0..<actionCount { put(Double(actionHistory[i]), 0) }
        for k in 0..<3 { put(command[k], 0) }
        for f in 0..<footCount { put(footInContact[f] ? 1 : 0, 0) }
        if settings.natural.clock != nil {
            for f in 0..<footCount {
                let angle = 2 * Double.pi * footPhase(f)
                put(sin(angle), 0)
                put(cos(angle), 0)
            }
        }
        if configuration.terrainSensing != nil {
            if let surface = settings.surface {
                let direction = root.toWorld(topology.forwardAxis)
                let xy = SIMD2(direction.x, direction.y)
                let length = (xy * xy).sum().squareRoot()
                let heading = length > 1e-6 ? xy / length : SIMD2(1, 0)
                surface.sample(at: .init(root.position.x, root.position.y), heading: heading) { put($0, 0) }
            } else {
                for _ in 0..<BipedEnvironmentConfiguration.TerrainSensing.count { put(0, 0) }
            }
        }
        assert(index == settings.layout.count)
    }

    // MARK: Inspection

    func physicsState() -> PhysicsState {
        PhysicsState(qpos: Array(data.qpos), qvel: Array(data.qvel))
    }

    func viewerFrame() -> ViewerFrame {
        let positions = data.bodyPositions, orientations = data.bodyOrientations
        let com = data.subtreeCentersOfMass, free = topology.freeBody
        return ViewerFrame(
            bodyPositions: (0..<model.bodyCount).map {
                SIMD3(Float(positions[3 * $0]), Float(positions[3 * $0 + 1]), Float(positions[3 * $0 + 2]))
            },
            bodyOrientations: (0..<model.bodyCount).map {
                SIMD4(Float(orientations[4 * $0 + 1]), Float(orientations[4 * $0 + 2]), Float(orientations[4 * $0 + 3]),
                      Float(orientations[4 * $0]))
            },
            contactPoints: data.contacts.map { SIMD3(Float($0.pos.0), Float($0.pos.1), Float($0.pos.2)) },
            centerOfMass: SIMD3(Float(com[3 * free]), Float(com[3 * free + 1]), Float(com[3 * free + 2])),
            command: SIMD3<Float>(command),
            time: data.time)
    }
}
