import Foundation

/// Turns a `CharacterDescription` and `SimulationOptions` into MJCF XML that MuJoCo loads.
///
/// The output is deterministic: elements follow description order, and numbers are written in their shortest
/// round-trip decimal form, so the same inputs always give the same string. Angles are written in radians.
/// World geoms use contype 1 and conaffinity 2, so a character geom touches the world when its conaffinity has
/// bit 1 or its contype has bit 2 set. When any joint has a non-zero default angle, a keyframe named `default`
/// holds the standing pose.
public struct MJCFBuilder: Sendable {
    public var options: SimulationOptions

    public init(options: SimulationOptions = SimulationOptions()) {
        self.options = options
    }

    /// Builds the MJCF document, throwing a `BipedError` when the options are unusable.
    public func build(_ character: CharacterDescription) throws -> String {
        try validateOptions()
        var xml = XMLLines()
        xml.open("mujoco", [("model", character.name)])
        xml.leaf("compiler", [("angle", "radian")])
        var option = [("timestep", n(options.timestep)), ("gravity", n(options.gravity)),
                      ("integrator", options.integrator.rawValue)]
        if let cone = options.cone { option.append(("cone", cone.rawValue)) }
        if let impratio = options.impratio { option.append(("impratio", n(impratio))) }
        xml.leaf("option", option)
        let contact = character.contact
        xml.open("default")
        xml.leaf("geom", [("condim", String(contact.condim)), ("friction", n(contact.friction)),
                          ("solref", n(contact.solref)), ("solimp", n(contact.solimp))])
        xml.close("default")
        if let field = options.heightField {
            xml.open("asset")
            xml.leaf("hfield", [("name", "terrain"), ("nrow", String(field.rows)), ("ncol", String(field.columns)),
                                ("size", n([field.halfSize.x, field.halfSize.y, field.maxElevation, field.baseDepth]))]
                     + (field.elevation.map { [("elevation", n($0))] } ?? []))
            xml.close("asset")
        }
        xml.open("worldbody")
        writeWorld(into: &xml)
        writeBody(character.rootBody, of: character, into: &xml)
        xml.close("worldbody")
        if let exclusions = character.contactExclusions, !exclusions.isEmpty {
            xml.open("contact")
            for pair in exclusions { xml.leaf("exclude", [("body1", pair.first), ("body2", pair.second)]) }
            xml.close("contact")
        }
        xml.open("actuator")
        for actuator in character.actuators { writeActuator(actuator, of: character, into: &xml) }
        xml.close("actuator")
        if character.joints.contains(where: { $0.defaultAngle != 0 }) {
            xml.open("keyframe")
            xml.leaf("key", [("name", "default"), ("qpos", n(defaultPose(of: character)))])
            xml.close("keyframe")
        }
        xml.close("mujoco")
        return xml.text
    }

    private func validateOptions() throws {
        guard options.timestep > 0, options.timestep.isFinite else {
            throw BipedError("The simulation timestep must be positive (got \(options.timestep)).",
                             recovery: "Use a timestep such as 1/120 s.")
        }
        if let impratio = options.impratio, !(impratio >= 1 && impratio.isFinite) {
            throw BipedError("The friction impedance ratio must be at least 1 (got \(impratio)).",
                             recovery: "Use an impratio such as 1 or 10, or leave it unset.")
        }
        if let ground = options.ground, ground.halfSize.min() <= 0 {
            throw BipedError("The ground plane's size must be positive.", recovery: "Use a half size above zero.")
        }
        for box in options.terrainBoxes where box.halfExtents.min() <= 0 {
            throw BipedError("Terrain box '\(box.name)' has a non-positive half extent.", recovery: "Use half extents above zero.")
        }
        if let field = options.heightField {
            if let values = field.elevation {
                let (size, overflow) = field.rows.multipliedReportingOverflow(by: field.columns)
                guard !overflow, size == values.count, values.allSatisfy({ $0.isFinite && (0...1).contains($0) }) else { throw BipedError("Invalid normalised height-field samples.") }
            }
            guard field.rows >= 2, field.columns >= 2, field.halfSize.min() > 0, field.maxElevation > 0,
                  field.baseDepth > 0 else {
                throw BipedError("The height field needs at least 2 × 2 samples and positive sizes.",
                                 recovery: "Check rows, columns, halfSize, maxElevation and baseDepth.")
            }
        }
    }

    // MARK: World

    private func writeWorld(into xml: inout XMLLines) {
        xml.leaf("light", [("name", "key"), ("pos", "0 -3 4"), ("dir", "0 1 -1")])
        xml.leaf("light", [("name", "fill"), ("pos", "3 2 3"), ("dir", "-1 -1 -1")])
        let world = [("contype", "1"), ("conaffinity", "2")]
        if let ground = options.ground {
            xml.leaf("geom", [("name", "ground"), ("type", "plane"), ("size", n([ground.halfSize.x, ground.halfSize.y, 0.1]))]
                     + world + [("rgba", "0.22 0.25 0.24 1")])
        }
        for (index, box) in options.terrainBoxes.enumerated() {
            let shade = ["0.18 0.22 0.2 1", "0.19 0.23 0.21 1", "0.2 0.24 0.22 1"][index % 3]
            xml.leaf("geom", [("name", box.name), ("type", "box"), ("pos", n(box.center)), ("size", n(box.halfExtents))]
                     + world + [("rgba", shade)])
        }
        if options.heightField != nil {
            xml.leaf("geom", [("name", "terrain"), ("type", "hfield"), ("hfield", "terrain")] + world)
        }
    }

    // MARK: Bodies

    private func writeBody(_ body: CharacterDescription.Body, of character: CharacterDescription,
                           into xml: inout XMLLines) {
        var attributes = [("name", body.name), ("pos", n(body.position))]
        if body.orientation != CharacterDescription.identityRotation { attributes.append(("quat", n(body.orientation))) }
        xml.open("body", attributes)
        if let inertial = body.inertial {
            xml.leaf("inertial", [("pos", n(inertial.centerOfMass)), ("mass", n(inertial.mass)),
                                  ("diaginertia", n(inertial.diagonalInertia))])
        }
        for joint in character.joints where joint.body == body.name { writeJoint(joint, into: &xml) }
        for geom in character.geoms where geom.body == body.name { writeGeom(geom, into: &xml) }
        for site in character.sites where site.body == body.name {
            xml.leaf("site", [("name", site.name), ("pos", n(site.position)), ("size", n(site.radius))])
        }
        for child in character.children(of: body.name) { writeBody(child, of: character, into: &xml) }
        xml.close("body")
    }

    private func writeJoint(_ joint: CharacterDescription.Joint, into xml: inout XMLLines) {
        xml.leaf("joint", Self.jointAttributes(joint))
    }

    /// The attributes of a joint element.
    static func jointAttributes(_ joint: CharacterDescription.Joint) -> [(String, String)] {
        switch joint.kind {
        case .free:
            return [("name", joint.name), ("type", "free"), ("damping", format(joint.damping)),
                    ("armature", format(joint.armature))]
        case .hinge:
            let range = joint.range ?? CharacterDescription.Limits(0, 0)
            var attributes = [("name", joint.name), ("type", "hinge"), ("axis", format(joint.axis)),
                              ("range", format([range.lower, range.upper])), ("limited", "true"),
                              ("damping", format(joint.damping)), ("armature", format(joint.armature)),
                              ("stiffness", format(joint.stiffness))]
            if let soft = joint.limitSoftness {
                attributes += [("margin", format(soft.margin)), ("solreflimit", format([soft.solref.x, soft.solref.y])),
                               ("solimplimit", format([soft.solimp.x, soft.solimp.y, soft.solimp.z]))]
            }
            return attributes
        }
    }

    private func writeGeom(_ geom: CharacterDescription.Geom, into xml: inout XMLLines) {
        xml.leaf("geom", Self.geomAttributes(geom))
    }

    /// The attributes of a geom element.
    static func geomAttributes(_ geom: CharacterDescription.Geom) -> [(String, String)] {
        func n(_ value: Double) -> String { format(value) }
        func n(_ values: [Double]) -> String { format(values) }
        func n(_ v: SIMD3<Double>) -> String { format(v) }
        func n(_ v: SIMD4<Double>) -> String { format([v[0], v[1], v[2], v[3]]) }
        var attributes = [("name", geom.name)]
        switch geom.shape {
        case let .sphere(radius, center):
            attributes += [("type", "sphere"), ("size", n(radius)), ("pos", n(center))]
        case let .box(halfExtents, center, orientation):
            attributes += [("type", "box"), ("size", n(halfExtents)), ("pos", n(center))]
            if orientation != CharacterDescription.identityRotation { attributes.append(("quat", n(orientation))) }
        case let .capsule(radius, from, to):
            attributes += [("type", "capsule"), ("size", n(radius)), ("fromto", n([from.x, from.y, from.z, to.x, to.y, to.z]))]
        }
        switch geom.massSource {
        case let .mass(kg): attributes.append(("mass", n(kg)))
        case let .density(rho): attributes.append(("density", n(rho)))
        }
        if let friction = geom.friction { attributes.append(("friction", n(friction))) }
        if let condim = geom.condim { attributes.append(("condim", String(condim))) }
        attributes += [("contype", String(geom.collisionType)), ("conaffinity", String(geom.collisionAffinity))]
        return attributes
    }

    private func writeActuator(_ actuator: CharacterDescription.Actuator, of character: CharacterDescription,
                               into xml: inout XMLLines) {
        let range = actuator.controlRange ?? character.joint(named: actuator.joint)?.range ?? CharacterDescription.Limits(-1, 1)
        var attributes = [("name", actuator.name), ("joint", actuator.joint), ("kp", n(actuator.kp)),
                          ("kv", n(actuator.kd)), ("ctrlrange", n([range.lower, range.upper])), ("ctrllimited", "true")]
        if let limit = actuator.forceLimit {
            attributes += [("forcerange", n([-limit, limit])), ("forcelimited", "true")]
        }
        xml.leaf("position", attributes)
    }

    /// qpos of the standing pose, in MuJoCo's order: bodies depth-first as written, joints in description order.
    private func defaultPose(of character: CharacterDescription) -> [Double] {
        var qpos: [Double] = []
        func visit(_ body: CharacterDescription.Body) {
            for joint in character.joints where joint.body == body.name {
                switch joint.kind {
                case .free:
                    let q = body.orientation
                    qpos += [body.position.x, body.position.y, body.position.z, q[0], q[1], q[2], q[3]]
                case .hinge:
                    qpos.append(joint.defaultAngle)
                }
            }
            for child in character.children(of: body.name) { visit(child) }
        }
        visit(character.rootBody)
        return qpos
    }

    // MARK: Number formatting

    private func n(_ value: Double) -> String { Self.format(value) }
    private func n(_ values: [Double]) -> String { values.map(Self.format).joined(separator: " ") }
    private func n(_ v: SIMD2<Double>) -> String { n([v.x, v.y]) }
    private func n(_ v: SIMD3<Double>) -> String { n([v.x, v.y, v.z]) }
    private func n(_ v: SIMD4<Double>) -> String { n([v[0], v[1], v[2], v[3]]) }

    /// The shortest decimal that reads back as exactly `value`; integers without a fraction, and no negative zero.
    static func format(_ value: Double) -> String {
        if value == 0 { return "0" }
        if value == value.rounded(), abs(value) < 1e15 { return String(Int64(value)) }
        return value.description
    }

    static func format(_ values: [Double]) -> String { values.map(format).joined(separator: " ") }
    static func format(_ v: SIMD3<Double>) -> String { format([v.x, v.y, v.z]) }

    /// One self-closing XML element with attributes in the order given, for hand-built test models.
    static func element(_ tag: String, _ attributes: [(String, String)]) -> String {
        var lines = XMLLines()
        lines.leaf(tag, attributes)
        return lines.text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// An indented XML writer with attributes in the order given.
private struct XMLLines {
    private var lines: [String] = []
    private var depth = 0

    var text: String { lines.joined(separator: "\n") + "\n" }

    mutating func open(_ tag: String, _ attributes: [(String, String)] = []) {
        lines.append(indent + "<\(tag)\(render(attributes))>")
        depth += 1
    }

    mutating func close(_ tag: String) {
        depth -= 1
        lines.append(indent + "</\(tag)>")
    }

    mutating func leaf(_ tag: String, _ attributes: [(String, String)]) {
        lines.append(indent + "<\(tag)\(render(attributes))/>")
    }

    private var indent: String { String(repeating: "  ", count: depth) }

    private func render(_ attributes: [(String, String)]) -> String {
        attributes.map { " \($0.0)=\"\(escape($0.1))\"" }.joined()
    }

    private func escape(_ value: String) -> String {
        value.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;").replacingOccurrences(of: "\"", with: "&quot;")
    }
}
