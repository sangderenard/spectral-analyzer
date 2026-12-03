"""Authored MTL terms survive OBJ intake alongside the packed PBR table."""
from camera_designer.obj_loader import load_obj


def test_coloured_specular_and_ambient_survive_in_face_material_order():
    obj = """\
mtllib scene.mtl
v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
usemtl zinc
f 1 2 3
usemtl ruby
f 1 3 4
"""
    mtl = """\
newmtl ruby
Ka 0.1 0.2 0.3
Kd 0.8 0.1 0.2
Ks 0.9 0.2 0.4
Ns 10
Ke 1 2 3
newmtl zinc
Ka 0.05 0.06 0.07
Kd 0.4 0.5 0.6
Ks 0.2 0.7 0.9
Ns 200
"""
    legacy = load_obj(obj, mtl)
    assert len(legacy) == 4
    vertices, ids, pbr, names, terms = load_obj(obj, mtl, with_mtl_terms=True)
    assert vertices.shape == (2, 3, 3)
    assert names == ("ruby", "zinc")
    assert ids.tolist() == [1, 0]
    assert pbr[0, :3].tolist() == legacy[2][0, :3].tolist()
    assert pbr[0, 8:11].tolist() == [1.0, 2.0, 3.0]
    assert terms[0]["ka"] == [0.1, 0.2, 0.3]
    assert terms[0]["ks"] == [0.9, 0.2, 0.4]
    assert terms[0]["ns"] == 10.0
    assert terms[1]["ks"] == [0.2, 0.7, 0.9]
    assert terms[1]["ns"] == 200.0
