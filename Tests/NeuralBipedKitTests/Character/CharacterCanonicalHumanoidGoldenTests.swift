import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// The canonical humanoid built in Swift compiles to the same MuJoCo model as the Python reference builder's output.
@Suite struct CharacterCanonicalHumanoidGoldenTests {
    let ours: LoadedModel
    let reference: LoadedModel

    init() throws {
        let character = try CharacterDescription.canonicalHumanoid()
        ours = try LoadedModel(xml: try MJCFBuilder(options: .reference).build(character))
        reference = try LoadedModel(path: Fixtures.url("canonical_humanoid.reference.xml").path)
    }

    @Test func sizesMatch() {
        let a = ours.m, b = reference.m
        #expect(a.nq == b.nq)
        #expect(a.nv == b.nv)
        #expect(a.nu == b.nu)
        #expect(a.nbody == b.nbody)
        #expect(a.njnt == b.njnt)
        #expect(a.ngeom == b.ngeom)
        #expect(a.nsite == b.nsite)
        #expect(a.nu == 97)
    }

    @Test func optionsMatch() {
        #expect(ours.m.opt.timestep == reference.m.opt.timestep)
        #expect(ours.m.opt.integrator == reference.m.opt.integrator)
        #expect([ours.m.opt.gravity.0, ours.m.opt.gravity.1, ours.m.opt.gravity.2]
            == [reference.m.opt.gravity.0, reference.m.opt.gravity.1, reference.m.opt.gravity.2])
    }

    @Test func bodiesMatch() {
        #expect(ours.names(mjOBJ_BODY, count: ours.m.nbody) == reference.names(mjOBJ_BODY, count: reference.m.nbody))
        for i in 0..<Int(min(ours.m.nbody, reference.m.nbody)) {
            let name = ours.name(mjOBJ_BODY, i)
            let j = reference.id(mjOBJ_BODY, name)
            #expect(ours.name(mjOBJ_BODY, Int(ours.m.body_parentid[i]))
                == reference.name(mjOBJ_BODY, Int(reference.m.body_parentid[j])), "parent of \(name)")
            #expect(close(ours.m.body_mass[i], reference.m.body_mass[j]), "mass of \(name)")
            #expect(allClose(slice(ours.m.body_inertia, i, 3), slice(reference.m.body_inertia, j, 3)), "inertia of \(name)")
            #expect(allClose(slice(ours.m.body_pos, i, 3), slice(reference.m.body_pos, j, 3)), "position of \(name)")
            #expect(allClose(slice(ours.m.body_ipos, i, 3), slice(reference.m.body_ipos, j, 3)), "centre of mass of \(name)")
        }
    }

    @Test func jointsMatch() {
        #expect(ours.names(mjOBJ_JOINT, count: ours.m.njnt) == reference.names(mjOBJ_JOINT, count: reference.m.njnt))
        for i in 0..<Int(min(ours.m.njnt, reference.m.njnt)) {
            let name = ours.name(mjOBJ_JOINT, i)
            let j = reference.id(mjOBJ_JOINT, name)
            #expect(ours.m.jnt_type[i] == reference.m.jnt_type[j], "type of \(name)")
            #expect(ours.name(mjOBJ_BODY, Int(ours.m.jnt_bodyid[i]))
                == reference.name(mjOBJ_BODY, Int(reference.m.jnt_bodyid[j])), "body of \(name)")
            #expect(allClose(slice(ours.m.jnt_axis, i, 3), slice(reference.m.jnt_axis, j, 3)), "axis of \(name)")
            #expect(ours.m.jnt_limited[i] == reference.m.jnt_limited[j], "limited of \(name)")
            #expect(allClose(slice(ours.m.jnt_range, i, 2), slice(reference.m.jnt_range, j, 2)), "range of \(name)")
            #expect(close(ours.m.jnt_stiffness[i], reference.m.jnt_stiffness[j]), "stiffness of \(name)")
            let dofA = Int(ours.m.jnt_dofadr[i]), dofB = Int(reference.m.jnt_dofadr[j])
            let width = ours.m.jnt_type[i] == Int32(mjJNT_FREE.rawValue) ? 6 : 1
            for k in 0..<width {
                #expect(close(ours.m.dof_damping[dofA + k], reference.m.dof_damping[dofB + k]), "damping of \(name)")
                #expect(close(ours.m.dof_armature[dofA + k], reference.m.dof_armature[dofB + k]), "armature of \(name)")
            }
        }
    }

    @Test func geomsMatch() {
        #expect(Set(ours.names(mjOBJ_GEOM, count: ours.m.ngeom)) == Set(reference.names(mjOBJ_GEOM, count: reference.m.ngeom)))
        for i in 0..<Int(ours.m.ngeom) {
            let name = ours.name(mjOBJ_GEOM, i)
            let j = reference.id(mjOBJ_GEOM, name)
            guard j >= 0 else { continue }
            #expect(ours.m.geom_type[i] == reference.m.geom_type[j], "type of \(name)")
            #expect(ours.name(mjOBJ_BODY, Int(ours.m.geom_bodyid[i]))
                == reference.name(mjOBJ_BODY, Int(reference.m.geom_bodyid[j])), "body of \(name)")
            #expect(allClose(slice(ours.m.geom_size, i, 3), slice(reference.m.geom_size, j, 3)), "size of \(name)")
            #expect(allClose(slice(ours.m.geom_friction, i, 3), slice(reference.m.geom_friction, j, 3)), "friction of \(name)")
            #expect(allClose(slice(ours.m.geom_pos, i, 3), slice(reference.m.geom_pos, j, 3)), "position of \(name)")
            #expect(allClose(slice(ours.m.geom_quat, i, 4), slice(reference.m.geom_quat, j, 4)), "orientation of \(name)")
            #expect(allClose(slice(ours.m.geom_solref, i, Int(mjNREF)), slice(reference.m.geom_solref, j, Int(mjNREF))),
                    "solref of \(name)")
            #expect(allClose(slice(ours.m.geom_solimp, i, Int(mjNIMP)), slice(reference.m.geom_solimp, j, Int(mjNIMP))),
                    "solimp of \(name)")
            #expect(ours.m.geom_condim[i] == reference.m.geom_condim[j], "condim of \(name)")
            #expect(ours.m.geom_contype[i] == reference.m.geom_contype[j], "contype of \(name)")
            #expect(ours.m.geom_conaffinity[i] == reference.m.geom_conaffinity[j], "conaffinity of \(name)")
        }
    }

    @Test func actuatorsMatch() {
        #expect(ours.names(mjOBJ_ACTUATOR, count: ours.m.nu) == reference.names(mjOBJ_ACTUATOR, count: reference.m.nu))
        for i in 0..<Int(min(ours.m.nu, reference.m.nu)) {
            let name = ours.name(mjOBJ_ACTUATOR, i)
            let j = reference.id(mjOBJ_ACTUATOR, name)
            #expect(ours.name(mjOBJ_JOINT, Int(ours.m.actuator_trnid[2 * i]))
                == reference.name(mjOBJ_JOINT, Int(reference.m.actuator_trnid[2 * j])), "joint of \(name)")
            #expect(ours.m.actuator_gaintype[i] == reference.m.actuator_gaintype[j], "gain type of \(name)")
            #expect(ours.m.actuator_biastype[i] == reference.m.actuator_biastype[j], "bias type of \(name)")
            #expect(allClose(slice(ours.m.actuator_gainprm, i, Int(mjNGAIN)), slice(reference.m.actuator_gainprm, j, Int(mjNGAIN))),
                    "gains of \(name)")
            #expect(allClose(slice(ours.m.actuator_biasprm, i, Int(mjNBIAS)), slice(reference.m.actuator_biasprm, j, Int(mjNBIAS))),
                    "biases of \(name)")
            #expect(allClose(slice(ours.m.actuator_ctrlrange, i, 2), slice(reference.m.actuator_ctrlrange, j, 2)),
                    "control range of \(name)")
            #expect(allClose(slice(ours.m.actuator_forcerange, i, 2), slice(reference.m.actuator_forcerange, j, 2)),
                    "force range of \(name)")
            #expect(ours.m.actuator_ctrllimited[i] == reference.m.actuator_ctrllimited[j], "ctrllimited of \(name)")
            #expect(ours.m.actuator_forcelimited[i] == reference.m.actuator_forcelimited[j], "forcelimited of \(name)")
        }
    }

    @Test func descriptionMassMatchesCompiledMass() throws {
        let character = try CharacterDescription.canonicalHumanoid()
        let compiled = (0..<Int(ours.m.nbody)).reduce(0.0) { $0 + ours.m.body_mass[$1] }
        #expect(close(character.totalMass, compiled))
    }
}
