"""Local synthetic checks. No patient files or pretrained networks."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import trimesh

from dental_surface import synthetic_teeth, check_spec, surface, projection_check
from knee_ratio import fit_knee, synthetic_knee
from projection_fit import demo, teeth


class ProjectionChecks(unittest.TestCase):
    def test_knee_relative_scale(self):
        template=synthetic_knee()
        parts, rows=fit_knee(template,compact=True)
        self.assertEqual((len(parts),len(rows)),(8,8))
        before,target,after=([r[k] for r in rows] for k in ("before","target","after"))
        np.testing.assert_array_less(abs(np.log(np.divide(after,target))),
                                     abs(np.log(np.divide(before,target))))
        for index,view in enumerate(template.values()):
            for k,v in view.items():
                view[k]=(np.array(v)*(2+index)).tolist()
        scaled, _=fit_knee(template,compact=True)
        for a,b in zip(parts,scaled):
            np.testing.assert_allclose(a["fit"],b["fit"],atol=1e-5)
            self.assertTrue(trimesh.Trimesh(a["fit"],a["faces"],process=False).is_volume)
            if a["name"].endswith("left"):
                np.testing.assert_array_equal(a["fit"][:,1:],a["base"][:,1:])
        bad=synthetic_knee()
        bad["bilateral"]["tibia_right_width"]*=4
        with self.assertRaises(ValueError):
            fit_knee(bad,compact=True)
        bad=synthetic_knee()
        bad["front"]["femur_right_width"]=[[100,10],[100,88]]
        with self.assertRaises(ValueError):
            fit_knee(bad)

    def test_thickness_is_not_observed(self):
        shape=synthetic_teeth()["contours"][0]
        points=np.array(shape["points"])
        v,f=surface(points,shape["cut"],1100)
        same=projection_check(points,v,f)
        self.assertGreater(same,.90)
        self.assertEqual(same,projection_check(points,v*[1,5,1],f))
        broken=synthetic_teeth()
        broken["contours"][0]["points"]=[[10,10],[90,80],[30,100],[80,10],[70,110]]
        with self.assertRaises(ValueError):
            check_spec(broken)
        with self.assertRaises(ValueError):
            teeth(synthetic_teeth())

    def test_export(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            demo(root)
            for name in ("knee","teeth"):
                html=(root/name/"view.html").read_text(encoding="utf8")
                scene=json.loads(html.split('<script id="scene" type="application/json">')[1].split('</script>')[0])
                self.assertEqual(scene["badge"],"全合成演示")
                self.assertEqual(scene["kind"],name)
                expected = {"thin","thick"} if name == "teeth" else {"base","fit"}
                self.assertEqual(len(scene["parts"]),6 if name == "teeth" else 8)
                for p in scene["parts"]:
                    self.assertEqual(set(p) & {"base","fit","thin","thick"},expected)
                self.assertNotIn(str(root),html)
                for item in scene["views"]:
                    for k in ("src","overlay"):
                        self.assertTrue(item[k].startswith("data:image/png;base64,"))
            scene,record=teeth(synthetic_teeth(),root/"teeth"/"silhouette.png")
            self.assertFalse(record["validated_anatomy"])
            for p in scene["parts"]:
                np.testing.assert_array_equal(p["thin"][:,[0,2]],p["thick"][:,[0,2]])
                self.assertTrue(trimesh.Trimesh(p["thick"],p["faces"],process=False).is_volume)


if __name__=="__main__":
    unittest.main()
