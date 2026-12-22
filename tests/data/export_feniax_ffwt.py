"""Run FENIAX's FFWT benchmark (examples/MBDyn/cases.py) and export what moyra.intrinsic needs."""
import sys, pathlib, time, json
import numpy as np
EX = pathlib.Path("C:/Users/vm19436/Documents/gitDev/FENIAX/examples/MBDyn")
sys.path.insert(0, str(EX))
if not hasattr(np, "in1d"): np.in1d = np.isin
if not hasattr(np, "chararray"): np.chararray = np.char.chararray
import cases
import feniax.feniax_main, feniax.preprocessor.configuration as configuration

nm = int(sys.argv[1]); out = pathlib.Path(sys.argv[2])
tmp = pathlib.Path(f"run_nm{nm}"); tmp.mkdir(exist_ok=True)
inp = cases.ffwt_feniax(tmp / "sol", tmp, num_modes=nm)
config = configuration.Config(inp)
sol = feniax.feniax_main.main(input_obj=config)

def body(name, modes, coup, fem, pf):
    comp = dict(names=[int(k) for k in fem.component_names_int],
                nodes=[[int(i) for i in v] for v in fem.component_nodes_int],
                father=[None if v is None else int(v) for v in fem.component_father_int])
    print("component types", type(fem.component_names_int), type(fem.component_nodes_int), type(fem.component_father_int))
    d = {}
    for k in ["omega", "phi1l", "psi2l", "C0ab", "X_xdelta"]:
        d[f"{name}_{k}"] = np.array(getattr(modes, k))
    d[f"{name}_gamma1"] = np.array(coup.gamma1); d[f"{name}_gamma2"] = np.array(coup.gamma2)
    d[f"{name}_force_gravity"] = np.array(pf.force_gravity)
    d[f"{name}_comp"] = np.array(json.dumps(comp))
    d[f"{name}_Ma"] = np.array(fem.Ma)
    return d

data = {}
data.update(body("b0", sol.modesb0, sol.couplingsb0, config.fem, sol.pointforces_s1))
data.update(body("b1", sol.modesb1, sol.couplingsb1, config.multibody.fems["b1"], sol.pointforces_b1))
ra0 = np.array(sol.dynamicsystem_s1b0.ra); ra1 = np.array(sol.dynamicsystem_s1b1.ra)
data["t"] = np.array(sol.dynamicsystem_s1b0.t)
data["ref_wing_tip"] = ra0[:, :, -1]; data["ref_tip_tip"] = ra1[:, :, -1]
data["ref_theta"] = np.array(sol.multibodyconstraints_s1.theta["c01"])
data["ref_q_b0"] = np.array(sol.dynamicsystem_s1b0.q); data["ref_q_b1"] = np.array(sol.dynamicsystem_s1b1.q)
data["ref_ra_b0"] = ra0
data["ref_ra_b1"] = ra1
data["ref_Cab_b0"] = np.array(sol.dynamicsystem_s1b0.Cab); data["ref_Cab_b1"] = np.array(sol.dynamicsystem_s1b1.Cab)
data["ref_X1_b0"] = np.array(sol.dynamicsystem_s1b0.X1); data["ref_X3_b0"] = np.array(sol.dynamicsystem_s1b0.X3)
data["axis"] = np.array(cases.ffwt_axis()); data["K"] = cases.FFWT["K"]; data["C"] = cases.FFWT["C"]
data["gravity"] = cases.G_GRAV
np.savez_compressed(out, **data)
print("saved", out, {k: v.shape for k, v in data.items() if hasattr(v, "shape")})
print("comp b0:", json.loads(str(data["b0_comp"])))
print("force_gravity b0", data["b0_force_gravity"].shape, "last col", data["b0_force_gravity"][-1][:, -1])
print("C0ab b0 last", np.round(data["b0_C0ab"][:, :, -1], 3).tolist(), " b1 first", np.round(data["b1_C0ab"][:, :, 0], 3).tolist())
print("b1 phi1l node0 shape", data["b1_phi1l"].shape)
