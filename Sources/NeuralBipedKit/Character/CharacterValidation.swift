import Foundation

/// Checks a `CharacterDescription` for problems MuJoCo or the trainer would trip over, and reports the first one
/// as a `BipedError` naming the element and how to fix it.
struct CharacterValidator {
    private let d: CharacterDescription
    private let bodyNames: Set<String>
    private let jointsByName: [String: CharacterDescription.Joint]

    init(_ description: CharacterDescription) {
        d = description
        bodyNames = Set(description.bodies.map(\.name))
        jointsByName = Dictionary(description.joints.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
    }

    func validate() throws {
        try validateBodies()
        try validateJoints()
        try validateGeomsAndMass()
        try validateSites()
        try validateActuators()
        try validateRoles()
        try validateMirror()
    }

    private func fail(_ message: String, _ recovery: String) -> BipedError {
        BipedError("Character '\(d.name)': \(message)", recovery: recovery)
    }

    private func requireUnique(_ names: [String], kind: String, plural: String? = nil) throws {
        var seen: Set<String> = []
        for name in names where !seen.insert(name).inserted {
            throw fail("two \(plural ?? kind + "s") are named '\(name)'.", "Give every \(kind) a unique name.")
        }
    }

    private func requireBody(_ name: String, usedBy owner: String) throws {
        guard bodyNames.contains(name) else {
            throw fail("\(owner) refers to body '\(name)', which does not exist.", "Add the body or fix the name.")
        }
    }

    // MARK: Bodies

    private func validateBodies() throws {
        guard !d.bodies.isEmpty else { throw fail("has no bodies.", "Add at least a root body.") }
        try requireUnique(d.bodies.map(\.name), kind: "body", plural: "bodies")
        for body in d.bodies {
            if let parent = body.parent, !bodyNames.contains(parent) {
                throw fail("body '\(body.name)' has parent '\(parent)', which does not exist.",
                           "Add the parent body or fix the parent name.")
            }
            let q = body.orientation
            guard (q * q).sum() > 1e-12 else {
                throw fail("body '\(body.name)' has a zero orientation quaternion.", "Use (1, 0, 0, 0) for no rotation.")
            }
        }
        let roots = d.bodies.filter { $0.parent == nil }
        guard roots.count == 1, let root = roots.first else {
            throw fail("has \(roots.count) bodies without a parent (\(roots.map(\.name).joined(separator: ", "))).",
                       "Exactly one body, the root, may have no parent.")
        }
        guard root.name == d.roles.rootBody else {
            throw fail("the root role names '\(d.roles.rootBody)', but the parentless body is '\(root.name)'.",
                       "Set roles.rootBody to the body without a parent.")
        }
        let reachable = d.subtree(of: root.name)
        if let orphan = d.bodies.first(where: { !reachable.contains($0.name) }) {
            throw fail("body '\(orphan.name)' is part of a parent cycle and is not connected to the root.",
                       "Make every parent chain end at the root body.")
        }
    }

    // MARK: Joints

    private func validateJoints() throws {
        try requireUnique(d.joints.map(\.name), kind: "joint")
        var freeJoints = 0
        for joint in d.joints {
            try requireBody(joint.body, usedBy: "joint '\(joint.name)'")
            guard joint.damping >= 0, joint.armature >= 0, joint.stiffness >= 0 else {
                throw fail("joint '\(joint.name)' has negative damping, armature or stiffness.",
                           "Use zero or positive passive parameters.")
            }
            switch joint.kind {
            case .free:
                freeJoints += 1
                guard joint.body == d.roles.rootBody else {
                    throw fail("free joint '\(joint.name)' is on '\(joint.body)', not on the root body.",
                               "Only the root body may have a free joint; use hinges elsewhere.")
                }
            case .hinge:
                guard (joint.axis * joint.axis).sum() > 1e-12 else {
                    throw fail("hinge '\(joint.name)' has a zero axis.", "Give the hinge a non-zero axis.")
                }
                guard let range = joint.range else {
                    throw fail("hinge '\(joint.name)' has no range.", "Give every hinge a lower and upper limit.")
                }
                guard range.lower < range.upper else {
                    throw fail("joint '\(joint.name)' has an inverted range (lower \(range.lower) ≥ upper \(range.upper)).",
                               "Swap the limits so lower is below upper.")
                }
                guard joint.defaultAngle >= range.lower, joint.defaultAngle <= range.upper else {
                    throw fail("joint '\(joint.name)' has default angle \(joint.defaultAngle) outside its range.",
                               "Move the default angle inside [\(range.lower), \(range.upper)].")
                }
                if let soft = joint.limitSoftness {
                    guard soft.margin >= 0, soft.margin < (range.upper - range.lower) / 2, soft.solref.x > 0,
                          soft.solref.y > 0, soft.solimp.x > 0, soft.solimp.x <= soft.solimp.y, soft.solimp.y < 1,
                          soft.solimp.z > 0 else {
                        throw fail("joint '\(joint.name)' has an unusable soft limit.",
                                   "Use a margin under half the range, positive solref, and 0 < dmin ≤ dmax < 1 with a positive width.")
                    }
                }
            }
        }
        guard freeJoints == 1 else {
            throw fail("has \(freeJoints) free joints.", "Give the root body exactly one free joint.")
        }
    }

    // MARK: Geoms and mass

    private func validateGeomsAndMass() throws {
        try requireUnique(d.geoms.map(\.name), kind: "geom")
        for geom in d.geoms {
            try requireBody(geom.body, usedBy: "geom '\(geom.name)'")
            switch geom.shape {
            case let .sphere(radius, _):
                guard radius > 0 else { throw fail("geom '\(geom.name)' has a non-positive radius.", "Use a radius above zero.") }
            case let .box(halfExtents, _, orientation):
                guard halfExtents.min() > 0 else {
                    throw fail("geom '\(geom.name)' has a non-positive half extent.", "Use half extents above zero.")
                }
                guard (orientation * orientation).sum() > 1e-12 else {
                    throw fail("geom '\(geom.name)' has a zero orientation quaternion.", "Use (1, 0, 0, 0) for no rotation.")
                }
            case let .capsule(radius, from, to):
                guard radius > 0 else { throw fail("geom '\(geom.name)' has a non-positive radius.", "Use a radius above zero.") }
                guard from != to else {
                    throw fail("capsule '\(geom.name)' has the same start and end point.", "Give the capsule a length.")
                }
            }
            switch geom.massSource {
            case let .mass(kg) where kg <= 0:
                throw fail("geom '\(geom.name)' has non-positive mass \(kg) kg.", "Give every geom a mass above zero.")
            case let .density(rho) where rho <= 0:
                throw fail("geom '\(geom.name)' has non-positive density \(rho).", "Give every geom a density above zero.")
            default: break
            }
            if let friction = geom.friction, friction.min() < 0 {
                throw fail("geom '\(geom.name)' has negative friction.", "Use zero or positive friction coefficients.")
            }
            if let condim = geom.condim, ![1, 3, 4, 6].contains(condim) {
                throw fail("geom '\(geom.name)' has contact dimensionality \(condim).", "Use 1, 3, 4 or 6.")
            }
        }
        for body in d.bodies {
            if let inertial = body.inertial {
                guard inertial.mass > 0, inertial.diagonalInertia.min() > 0 else {
                    throw fail("body '\(body.name)' has non-positive inertial mass or inertia.",
                               "Use a mass and principal moments above zero.")
                }
            } else if d.bodyMass(body) <= 0 {
                throw fail("body '\(body.name)' has no mass: no inertial and no geoms.",
                           "Add a geom with mass or an explicit inertial to the body.")
            }
        }
        for pair in d.contactExclusions ?? [] {
            try requireBody(pair.first, usedBy: "a contact exclusion")
            try requireBody(pair.second, usedBy: "a contact exclusion")
            guard pair.first != pair.second else {
                throw fail("contact exclusion names '\(pair.first)' twice.", "Exclude two different bodies.")
            }
        }
    }

    // MARK: Sites

    private func validateSites() throws {
        try requireUnique(d.sites.map(\.name), kind: "site")
        for site in d.sites {
            try requireBody(site.body, usedBy: "site '\(site.name)'")
            guard site.radius > 0 else { throw fail("site '\(site.name)' has a non-positive radius.", "Use a radius above zero.") }
        }
    }

    // MARK: Actuators

    private func validateActuators() throws {
        try requireUnique(d.actuators.map(\.name), kind: "actuator")
        var actuated: Set<String> = []
        for actuator in d.actuators {
            guard let joint = jointsByName[actuator.joint] else {
                throw fail("actuator '\(actuator.name)' drives joint '\(actuator.joint)', which does not exist.",
                           "Point the actuator at an existing hinge or remove it.")
            }
            guard joint.kind == .hinge else {
                throw fail("actuator '\(actuator.name)' drives free joint '\(joint.name)'.", "Actuators may only drive hinges.")
            }
            guard actuated.insert(joint.name).inserted else {
                throw fail("joint '\(joint.name)' has more than one actuator.", "Drive each hinge with one actuator.")
            }
            guard actuator.kp > 0, actuator.kd >= 0 else {
                throw fail("actuator '\(actuator.name)' has kp \(actuator.kp) and kd \(actuator.kd).",
                           "Use kp above zero and kd of zero or more.")
            }
            if let limit = actuator.forceLimit, limit <= 0 {
                throw fail("actuator '\(actuator.name)' has a non-positive force limit.", "Use a limit above zero, or none.")
            }
            if let range = actuator.controlRange, range.lower >= range.upper {
                throw fail("actuator '\(actuator.name)' has an inverted control range.", "Swap the limits so lower is below upper.")
            }
        }
        guard !d.actuators.isEmpty else { throw fail("has no actuators.", "Add a position actuator for each driven hinge.") }
    }

    // MARK: Roles

    private func validateRoles() throws {
        let roles = d.roles
        guard roles.feet.count == 2 else {
            throw fail("declares \(roles.feet.count) feet; a biped needs two.",
                       "Add roles.feet entries for the left and right foot bodies with their contact geoms.")
        }
        let geomBodies = Dictionary(d.geoms.map { ($0.name, $0.body) }, uniquingKeysWith: { first, _ in first })
        for foot in roles.feet {
            try requireBody(foot.body, usedBy: "a foot role")
            guard !foot.contactGeoms.isEmpty else {
                throw fail("foot '\(foot.body)' has no contact geoms.", "List the geoms that touch the ground.")
            }
            let subtree = d.subtree(of: foot.body)
            for name in foot.contactGeoms {
                guard let body = geomBodies[name] else {
                    throw fail("foot '\(foot.body)' lists contact geom '\(name)', which does not exist.", "Fix the geom name.")
                }
                guard subtree.contains(body) else {
                    throw fail("contact geom '\(name)' of foot '\(foot.body)' is on '\(body)', outside the foot.",
                               "Use geoms on the foot body or on bodies below it.")
                }
            }
        }
        guard roles.feet[0].body != roles.feet[1].body else {
            throw fail("both feet are body '\(roles.feet[0].body)'.", "Name two different foot bodies.")
        }
        try requireBody(roles.up.body, usedBy: "the up reference")
        guard (roles.up.axis * roles.up.axis).sum() > 1e-12 else {
            throw fail("the up reference has a zero axis.", "Use the body-frame axis that points up when standing.")
        }
        guard roles.standingRootHeight > 0 else {
            throw fail("standing root height is \(roles.standingRootHeight).", "Use the root's height when standing, above zero.")
        }
        try requireUnique(roles.groups.map(\.name), kind: "joint group")
        for group in roles.groups {
            guard !group.joints.isEmpty else { throw fail("joint group '\(group.name)' is empty.", "List its joints or remove it.") }
            for name in group.joints where jointsByName[name] == nil {
                throw fail("joint group '\(group.name)' lists joint '\(name)', which does not exist.", "Fix the joint name.")
            }
        }
    }

    // MARK: Mirror

    private func mismatch(_ message: String, _ recovery: String) -> BipedError {
        fail("mirror pair mismatch: \(message)", recovery)
    }

    private func validateMirror() throws {
        let mirror = d.roles.mirror
        guard (mirror.lateralAxis * mirror.lateralAxis).sum() > 1e-12 else {
            throw mismatch("the lateral axis is zero.", "Use the world axis pointing from the left side to the right.")
        }
        let bodyPartner = try partners(mirror.bodyPairs, kind: "body", exists: bodyNames.contains)
        let jointPartner = try partners(mirror.jointPairs, kind: "joint", exists: { jointsByName[$0] != nil })
        let footBodies = d.roles.feet.map(\.body)
        if footBodies.count == 2, bodyPartner[footBodies[0]] != footBodies[1] {
            throw mismatch("the feet '\(footBodies[0])' and '\(footBodies[1])' are not a mirrored body pair.",
                           "Add the two foot bodies to roles.mirror.bodyPairs.")
        }
        let flipped = Set(mirror.signFlippedJoints)
        for name in mirror.signFlippedJoints where jointsByName[name] == nil {
            throw mismatch("sign-flipped joint '\(name)' does not exist.", "Fix the joint name.")
        }
        let actuated = Set(d.actuators.map(\.joint))
        let frames = CharacterGeometry.worldRotations(bodies: d.bodies)
        for joint in d.joints where joint.kind == .hinge {
            guard let mate = jointsByName[jointPartner[joint.name] ?? joint.name] else { continue }
            guard mate.kind == .hinge else {
                throw mismatch("joint '\(joint.name)' is paired with free joint '\(mate.name)'.", "Pair hinges with hinges.")
            }
            if mate.name != joint.name {
                let sameBody = mate.body == joint.body
                guard sameBody || bodyPartner[joint.body] == mate.body else {
                    throw mismatch("joints '\(joint.name)' and '\(mate.name)' are on bodies '\(joint.body)' and '\(mate.body)', which are not a mirrored pair.",
                                   "Pair the bodies in roles.mirror.bodyPairs, or fix the joint pair.")
                }
                guard actuated.contains(joint.name) == actuated.contains(mate.name) else {
                    throw mismatch("only one of joints '\(joint.name)' and '\(mate.name)' has an actuator.",
                                   "Actuate both joints of a mirrored pair, or neither.")
                }
                guard flipped.contains(joint.name) == flipped.contains(mate.name) else {
                    throw mismatch("joint '\(joint.name)' and its mirror '\(mate.name)' disagree on whether the angle flips sign.",
                                   "List both or neither in roles.mirror.signFlippedJoints.")
                }
            }
            let alignment = CharacterGeometry.mirrorAlignment(joint, mate, frames: frames, lateralAxis: mirror.lateralAxis)
            guard abs(abs(alignment) - 1) < 1e-6 else {
                let what = mate.name == joint.name
                    ? "unpaired joint '\(joint.name)' has an axis neither along nor across the lateral axis"
                    : "the axes of '\(joint.name)' and '\(mate.name)' are not mirror images"
                throw mismatch("\(what), so it cannot be mirrored.",
                               "Pair it with its mirror image, or align its axis with the character's frame.")
            }
            guard (alignment > 0) == flipped.contains(joint.name) else {
                throw mismatch("joint '\(joint.name)' is \(alignment > 0 ? "not " : "")listed as sign-flipped, but its axis geometry says it \(alignment > 0 ? "flips" : "does not flip").",
                               "Fill signFlippedJoints with MirrorSymmetry.signFlippedJoints(...).")
            }
        }
    }

    private func partners(_ pairs: [CharacterDescription.MirrorPair], kind: String,
                          exists: (String) -> Bool) throws -> [String: String] {
        var partner: [String: String] = [:]
        for pair in pairs {
            for name in [pair.left, pair.right] where !exists(name) {
                throw mismatch("\(kind) pair (\(pair.left), \(pair.right)) names '\(name)', which does not exist.",
                               "Fix the name in roles.mirror.")
            }
            guard pair.left != pair.right else {
                throw mismatch("\(kind) '\(pair.left)' is paired with itself.", "Leave centre elements unpaired.")
            }
            for name in [pair.left, pair.right] where partner[name] != nil {
                throw mismatch("\(kind) '\(name)' appears in more than one pair.", "Pair each element at most once.")
            }
            partner[pair.left] = pair.right
            partner[pair.right] = pair.left
        }
        return partner
    }
}
