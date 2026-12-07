import Foundation

extension CharacterDescription {
    /// The Python reference's humanoid (74 skeleton joints, 97 actuated hinges), reproduced exactly, defects
    /// included: it weighs 121.9 kg against its declared 78 kg, its y-up to z-up conversion is a reflection (forward
    /// is -y and the flexion hinges bend sideways), its heel and forefoot contact boxes are swapped, its pelvis hinges
    /// act against a 1 g root body, and a gain floor lifts finger and jaw gains. It exists for comparison with the
    /// reference only (the golden test's subject); use `humanoid(_:)` for a correct humanoid.
    public static func canonicalHumanoid() throws -> CharacterDescription {
        guard let url = NeuralBipedKitResources.canonicalBipedURL else {
            throw BipedError("The canonical humanoid description is missing from the kit's resources.",
                             recovery: "Rebuild the package so canonical_human_biped_v2.json is bundled.")
        }
        return try canonicalHumanoid(contentsOf: url)
    }

    /// Loads a canonical biped JSON file (schema `neural_biped_training_manifest_v001`) the way the Python
    /// reference's MuJoCo model builder interprets it: same bodies, geoms, masses, joint axes, limits and gains,
    /// with numbers rounded exactly as the reference writes them.
    public static func canonicalHumanoid(contentsOf url: URL) throws -> CharacterDescription {
        let file: CanonicalFile
        do {
            file = try JSONDecoder().decode(CanonicalFile.self, from: Data(contentsOf: url))
        } catch {
            throw BipedError("Could not read the canonical biped file \(url.lastPathComponent): \(error.localizedDescription)",
                             recovery: "Check that the file is a canonical biped JSON document.")
        }
        guard file.schema_id == CanonicalFile.schema else {
            throw BipedError("Canonical biped file has schema '\(file.schema_id)', expected '\(CanonicalFile.schema)'.",
                             recovery: "Use a file written for the \(CanonicalFile.schema) schema.")
        }
        return try CanonicalHumanoidBuilder(file).build()
    }
}

// MARK: - File format

/// The parts of the canonical biped JSON the model needs. Names follow the file's keys.
private struct CanonicalFile: Decodable {
    static let schema = "neural_biped_training_manifest_v001"

    struct Joint: Decodable {
        let name: String
        let parent: String?
        let position_m: [Double]
    }

    struct Segment: Decodable {
        let name: String
        let ml_label: String
        let radius_m: Double
        let mass_kg: Double
    }

    struct Control: Decodable {
        let source_joint: String
        let policy_joint: String
        let component: String
        let mujoco_joint: String
        let kp: Double
        let limit_rad: [Double]
    }

    let schema_id: String
    let joints: [Joint]
    let segments: [Segment]
    let full_policy_control_map: [Control]
}

// MARK: - Port of mujoco_model_builder.py (full humanoid detail)

private struct CanonicalHumanoidBuilder {
    typealias D = CharacterDescription

    let file: CanonicalFile
    let positions: [String: SIMD3<Double>]
    let childrenByParent: [String: [String]]
    let controlsBySource: [String: [CanonicalFile.Control]]

    init(_ file: CanonicalFile) throws {
        self.file = file
        var positions: [String: SIMD3<Double>] = [:]
        var children: [String: [String]] = [:]
        for joint in file.joints {
            let p = joint.position_m
            guard p.count == 3 else {
                throw BipedError("Canonical joint '\(joint.name)' has \(p.count) position values, expected 3.",
                                 recovery: "Fix position_m in the canonical biped file.")
            }
            // The file is y-up; MuJoCo is z-up. The reference swaps y and z (a reflection, kept for parity).
            positions[joint.name] = SIMD3(p[0], p[2], p[1])
            if let parent = joint.parent { children[parent, default: []].append(joint.name) }
        }
        self.positions = positions
        childrenByParent = children
        controlsBySource = Dictionary(grouping: file.full_policy_control_map, by: \.source_joint)
    }

    func build() throws -> D {
        guard let pelvis = positions["pelvis"] else {
            throw BipedError("The canonical biped file has no 'pelvis' joint.", recovery: "Use a complete canonical biped file.")
        }
        var bodies = [D.Body(name: "root", parent: nil, position: q4(pelvis),
                             inertial: D.Inertial(mass: 0.001, diagonalInertia: SIMD3(repeating: 0.0001)))]
        // MuJoCo applies no class defaults to the reference's <freejoint>, so the root has no damping or armature.
        var joints = [D.Joint.free(name: "root", body: "root")]
        var geoms: [D.Geom] = []
        var sites: [D.Site] = []
        func visit(_ source: String, parentSource: String, parentBody: String) {
            let position = positions[source] ?? .zero
            let body = Self.bodyName(source)
            bodies.append(D.Body(name: body, parent: parentBody, position: q4(position - (positions[parentSource] ?? .zero))))
            for control in controlsBySource[source] ?? [] {
                let lower = control.limit_rad.first ?? -0.75, upper = control.limit_rad.last ?? 0.75
                joints.append(D.Joint(name: control.mujoco_joint, body: body, axis: Self.axis(control.component),
                                      range: D.Limits(Self.degreeRounded(lower), Self.degreeRounded(upper)),
                                      damping: Self.jointDamping, armature: Self.jointArmature))
            }
            appendGeoms(for: source, body: body, position: position, geoms: &geoms, sites: &sites)
            for child in childrenByParent[source] ?? [] { visit(child, parentSource: source, parentBody: body) }
        }
        visit("pelvis", parentSource: "pelvis", parentBody: "root")

        let actuators = file.full_policy_control_map.map { control in
            D.Actuator(name: "\(control.mujoco_joint)_pd", joint: control.mujoco_joint,
                       kp: q(max(control.kp, Self.kpFloor(policyJoint: control.policy_joint, component: control.component)), 4),
                       controlRange: D.Limits(q(control.limit_rad.first ?? -0.75, 5), q(control.limit_rad.last ?? 0.75, 5)))
        }
        let roles = try makeRoles(bodies: bodies, joints: joints)
        return try D(name: "canonical_human_biped_v2", bodies: bodies, joints: joints, geoms: geoms, sites: sites,
                     actuators: actuators,
                     contact: D.ContactDefaults(condim: 4, friction: SIMD3(0.95, 0.035, 0.002), solref: SIMD2(0.012, 1.0),
                                                solimp: SIMD3(0.92, 0.98, 0.001)),
                     roles: roles)
    }

    // Reference `_body_geoms`: a mass-carrying capsule to each child, plus contact shapes on the pelvis, feet, toes
    // and hands, plus a sphere on every leaf but the toes.
    private func appendGeoms(for source: String, body: String, position: SIMD3<Double>,
                             geoms: inout [D.Geom], sites: inout [D.Site]) {
        let massOnly = (0, 0), contact = (2, 1)
        func add(_ name: String, _ shape: D.Shape, mass: Double, _ collision: (Int, Int)) {
            geoms.append(D.Geom(name: name, body: body, shape: shape, massSource: .mass(kilograms: q(mass, 4)),
                                collisionType: collision.0, collisionAffinity: collision.1))
        }
        let children = childrenByParent[source] ?? []
        for child in children {
            let offset = (positions[child] ?? .zero) - position
            guard (offset * offset).sum().squareRoot() >= 0.015 else { continue }
            let label = Self.segmentLabel(child)
            add("\(body)_to_\(Self.bodyName(child))",
                .capsule(radius: q(radius(label, fallback: Self.fallbackRadius(child)), 4), from: .zero, to: q4(offset)),
                mass: mass(label, fallback: Self.fallbackMass(child)), massOnly)
        }
        let side = source.hasPrefix("l_") ? "left" : "right"
        switch source {
        case "pelvis":
            add("pelvis_core_contact", .sphere(radius: q(radius("pelvis", fallback: 0.105), 4), center: .zero),
                mass: mass("pelvis", fallback: 11.0), contact)
        case "l_foot", "r_foot":
            let footMass = q(mass("\(side)_foot", fallback: 1.1), 4)
            let pieces: [(String, Double, SIMD3<Double>, Double)] = [
                ("heel", -0.095, SIMD3(0.088, 0.045, 0.024), 0.20),
                ("midfoot", -0.010, SIMD3(0.098, 0.050, 0.024), 0.30),
                ("forefoot", 0.075, SIMD3(0.104, 0.052, 0.024), 0.25),
            ]
            for (piece, y, halfExtents, fraction) in pieces {
                add("\(side)_\(piece)_contact",
                    .box(halfExtents: halfExtents, center: SIMD3(0, y, -0.083), orientation: D.identityRotation),
                    mass: footMass * fraction, contact)
            }
            sites.append(D.Site(name: "\(side)_sole_probe", body: body,
                                position: SIMD3(side == "left" ? -0.015 : 0.015, 0.050, -0.115), radius: 0.015))
        case "l_toe", "r_toe":
            add("\(side)_toe_tip_contact", .sphere(radius: 0.024, center: SIMD3(0, 0.02, -0.022)), mass: 0.07, contact)
        case "l_hand", "r_hand":
            add("\(side)_palm_contact",
                .box(halfExtents: SIMD3(0.05, 0.02, 0.07), center: .zero, orientation: D.identityRotation),
                mass: 0.16, contact)
        default:
            break
        }
        if children.isEmpty, source != "l_toe", source != "r_toe" {
            let label = Self.segmentLabel(source)
            add("\(body)_terminal_contact", .sphere(radius: q(radius(label, fallback: Self.fallbackRadius(source)), 4), center: .zero),
                mass: mass(label, fallback: Self.fallbackMass(source)), massOnly)
        }
    }

    private func segment(_ label: String) -> CanonicalFile.Segment? {
        file.segments.first { $0.ml_label == label || $0.name == label }
    }

    private func radius(_ label: String, fallback: Double) -> Double { segment(label)?.radius_m ?? fallback }

    private func mass(_ label: String, fallback: Double) -> Double {
        let value = segment(label)?.mass_kg ?? 0
        return value > 0 ? value : fallback
    }

    private func makeRoles(bodies: [D.Body], joints: [D.Joint]) throws -> D.Roles {
        let bodyNames = Set(bodies.map(\.name))
        let bodyPairs = bodies.compactMap { body -> D.MirrorPair? in
            guard body.name.hasPrefix("left_") else { return nil }
            let right = "right_" + body.name.dropFirst("left_".count)
            return bodyNames.contains(right) ? D.MirrorPair(left: body.name, right: right) : nil
        }
        let jointNames = Set(joints.map(\.name))
        let jointPairs = joints.compactMap { joint -> D.MirrorPair? in
            guard joint.name.hasPrefix("l_") else { return nil }
            let right = "r_" + joint.name.dropFirst(2)
            return jointNames.contains(right) ? D.MirrorPair(left: joint.name, right: right) : nil
        }
        let lateral = SIMD3<Double>(1, 0, 0)
        let mirror = D.MirrorSymmetry(
            lateralAxis: lateral, bodyPairs: bodyPairs, jointPairs: jointPairs,
            signFlippedJoints: D.MirrorSymmetry.signFlippedJoints(bodies: bodies, joints: joints, jointPairs: jointPairs,
                                                                  lateralAxis: lateral))
        let feet = ["left", "right"].map { side in
            D.Foot(body: "\(side)_foot", contactGeoms: ["heel", "midfoot", "forefoot", "toe_tip"].map { "\(side)_\($0)_contact" })
        }
        return D.Roles(rootBody: "root", feet: feet, up: D.UpReference(body: "pelvis"),
                       standingRootHeight: Self.standingRootHeight, mirror: mirror, groups: groups())
    }

    /// Curriculum groups by skeleton region, over the actuated hinges.
    private func groups() -> [D.JointGroup] {
        let regions: [(String, (String) -> Bool)] = [
            ("spine", { $0.hasPrefix("spine_") }),
            ("head", { ["neck", "head", "jaw"].contains($0) }),
            ("arms", { ["clavicle", "scapula", "upper_arm", "lower_arm"].contains(where: $0.contains) }),
            ("hands", { ["hand", "thumb", "index", "middle", "ring", "little"].contains(where: $0.contains) }),
            ("toes", { $0.hasSuffix("_toe") }),
        ]
        return regions.map { name, matches in
            D.JointGroup(name: name, joints: file.full_policy_control_map.filter { matches($0.source_joint) }.map(\.mujoco_joint))
        }
    }

    // MARK: Reference constants and tables

    /// The reference's hinge defaults (`<joint damping="3.0" armature="0.025">`).
    static let jointDamping = 3.0
    static let jointArmature = 0.025
    /// The reference environment's standing target height for the root (`_target_stance_height`).
    static let standingRootHeight = 0.94

    static func bodyName(_ source: String) -> String {
        if source.hasPrefix("l_") { return "left_" + source.dropFirst(2) }
        if source.hasPrefix("r_") { return "right_" + source.dropFirst(2) }
        return source
    }

    static func axis(_ component: String) -> SIMD3<Double> {
        switch component {
        case "abduction", "roll": return SIMD3(1, 0, 0)
        case "twist", "yaw": return SIMD3(0, 0, 1)
        default: return SIMD3(0, 1, 0)
        }
    }

    /// Reference `_kp_for_policy_joint`; the file's gain is raised to at least this.
    static func kpFloor(policyJoint joint: String, component: String) -> Double {
        var base = 55.0
        if joint.contains("upper_leg") { base = 220 }
        else if joint.contains("lower_leg") { base = 205 }
        else if joint.contains("foot") { base = 155 }
        else if joint.contains("toe") { base = 70 }
        else if joint.hasPrefix("spine") { base = 125 }
        else if joint == "neck" || joint == "head" { base = 30 }
        else if ["upper_arm", "clavicle", "scapula"].contains(where: joint.contains) { base = 38 }
        else if joint.contains("lower_arm") || joint.contains("hand") { base = 30 }
        if component == "roll" { base *= 0.82 } else if component == "yaw" { base *= 0.70 }
        return base
    }

    /// Reference `_segment_label_for_child`: which segment's radius and mass a capsule ending at `child` uses.
    static func segmentLabel(_ child: String) -> String {
        for finger in ["thumb", "index", "middle", "ring", "little"] {
            if child.hasPrefix("l_\(finger)") { return "left_\(finger)" }
            if child.hasPrefix("r_\(finger)") { return "right_\(finger)" }
        }
        let centre = [
            "pelvis": "pelvis", "spine_lower": "lower_torso", "spine_mid": "lower_torso", "spine_upper": "upper_torso",
            "neck": "upper_torso", "head": "head", "jaw": "jaw",
        ]
        let sided = [
            "upper_arm": "upper_arm", "upper_arm_twist": "upper_arm_twist", "lower_arm": "forearm",
            "lower_arm_twist": "forearm_twist", "hand": "palm",
            "upper_leg": "thigh", "upper_leg_twist": "thigh", "lower_leg": "thigh_twist", "lower_leg_twist": "shank",
            "foot": "shank_twist", "toe": "foot",
        ]
        if let label = centre[child] { return label }
        for (prefix, side) in [("l_", "left_"), ("r_", "right_")] where child.hasPrefix(prefix) {
            if let label = sided[String(child.dropFirst(prefix.count))] { return side + label }
        }
        return child
    }

    static func fallbackRadius(_ joint: String) -> Double {
        if ["thumb", "index", "middle", "ring", "little"].contains(where: joint.contains) { return 0.010 }
        if joint.contains("hand") { return 0.035 }
        if joint.contains("arm") { return 0.045 }
        if joint.contains("leg") || joint.contains("thigh") { return 0.055 }
        if joint.contains("foot") || joint.contains("toe") { return 0.035 }
        if joint.contains("head") || joint.contains("neck") { return 0.055 }
        return 0.040
    }

    static func fallbackMass(_ joint: String) -> Double {
        if ["thumb", "index", "middle", "ring", "little"].contains(where: joint.contains) { return 0.035 }
        if joint.contains("hand") { return 0.20 }
        if joint.contains("arm") { return 0.80 }
        if joint.contains("leg") { return 2.0 }
        if joint.contains("foot") || joint.contains("toe") { return 0.50 }
        if joint.contains("head") { return 2.0 }
        return 0.40
    }

    // MARK: Rounding as the reference writes numbers

    /// `value` rounded to `digits` decimals the way Python's `f"{value:.Nf}"` writes it.
    func q(_ value: Double, _ digits: Int) -> Double {
        Double(String(format: "%.\(digits)f", value)) ?? value
    }

    func q4(_ v: SIMD3<Double>) -> SIMD3<Double> { SIMD3(q(v.x, 4), q(v.y, 4), q(v.z, 4)) }

    /// A limit as the reference writes it: converted to degrees, rounded to 3 decimals, read back by MuJoCo.
    static func degreeRounded(_ radians: Double) -> Double {
        let degrees = Double(String(format: "%.3f", radians * (180.0 / .pi))) ?? radians * (180.0 / .pi)
        return degrees * (.pi / 180.0)
    }
}
