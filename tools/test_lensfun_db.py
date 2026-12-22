#!/usr/bin/env python3
"""Tests for tools/lensfun_db.py (standard library only)."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lensfun_db  # noqa: E402

XML = """<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE lensdatabase SYSTEM "lensfun-database.dtd">
<lensdatabase version="2">
  <mount><name>Test S</name><compat>Test F</compat><compat>M42</compat></mount>
  <camera><maker>Testco</maker><model>Testco One</model><model lang="en">One</model><mount>Test S</mount><cropfactor>1.6</cropfactor></camera>
  <lens>
    <maker>Testco</maker><model lang="de">Testo 18-55</model><model>Testco 18-55mm f/3.5</model>
    <mount>Test S</mount><cropfactor>1.6</cropfactor><aspect-ratio>3:2</aspect-ratio>
    <calibration>
      <!-- a comment -->
      <distortion model="ptlens" focal="55" a="0.001" b="-0.002" c="0.003"/>
      <distortion model="poly3" focal="18" k1="-0.02"/>
      <tca model="poly3" focal="18" vr="1.0002" br="0.0001" vb="0.9998"/>
      <vignetting model="pa" focal="18" aperture="3.5" distance="10" k1="-0.5" k2="0.1" k3="0"/>
      <vignetting model="pa" focal="18" aperture="3.5" distance="1000" k1="-0.4" k2="0.1" k3="0"/>
    </calibration>
  </lens>
  <lens><maker>Testco</maker><model>No calibration</model><mount>Test S</mount><cropfactor>1</cropfactor></lens>
  <lens><maker>Fishy</maker><model>Fish 8mm</model><mount>Test F</mount><cropfactor>1</cropfactor><type>fisheye</type>
    <calibration><distortion model="poly5" focal="8" k1="0.1" k2="0.01"/><tca model="linear" focal="8" kr="1.001" kb="0.999"/></calibration></lens>
</lensdatabase>
"""


class LensfunDbTest(unittest.TestCase):
    def test_build(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "test.xml"), "w") as f:
                f.write(XML)
            data = lensfun_db.build(d, "abc")
        self.assertEqual(data["cams"], [["Testco", "Testco One", "Test S", 1.6]])
        self.assertEqual(data["mounts"], {"Test S": ["M42", "Test F"]})
        self.assertEqual([l["n"] for l in data["lenses"]], ["Fish 8mm", "Testco 18-55mm f/3.5"])
        fish, kit = data["lenses"]
        self.assertEqual(fish["t"], "fisheye")
        self.assertEqual(fish["d"], [[8, "5", 0.1, 0.01]])
        self.assertEqual(fish["tc"], [[8, "l", 1.001, 0.999]])
        self.assertEqual(kit["c"], 1.6)
        self.assertEqual(kit["a"], 1.5)
        self.assertEqual(kit["d"], [[18, "3", -0.02], [55, "p", 0.001, -0.002, 0.003]])
        self.assertEqual(kit["tc"], [[18, "3", 1.0002, 0, 0.0001, 0.9998, 0, 0]])
        self.assertEqual(kit["v"], [[18, 3.5, -0.4, 0.1, 0]])     # the farther distance wins
        self.assertIn("abc", data["source"])

    def test_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.xml"), "w") as f:
                f.write(XML)
            one = json.dumps(lensfun_db.build(d, "x"), sort_keys=True)
            two = json.dumps(lensfun_db.build(d, "x"), sort_keys=True)
        self.assertEqual(one, two)


if __name__ == "__main__":
    unittest.main()
