import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
import MD_Wetting as w

class TestWetting(unittest.TestCase):
    def setUp(self):
        self.db=w.materials(w.DATA/'paper_table1.csv')
    def test_table(self):
        self.assertEqual(len(self.db),74)
        self.assertAlmostEqual(w.surface_tension(self.db['water']),80.2,delta=.5)
        self.assertAlmostEqual(w.surface_tension(self.db['acetone']),24.5,delta=.2)
    def test_surface_workbook(self):
        rows=w.read_rows(w.DATA/'workbook_surface.csv');db=w.materials(w.DATA/'workbook_surface.csv')
        for r in rows:
            self.assertAlmostEqual(w.surface_tension(w.find_material(db,r['name']),alpha=.5041),float(r['eq7_cached']),places=10)
    def test_mixing_workbook(self):
        for r in w.read_rows(w.DATA/'workbook_mixing_checks.csv'):
            e,s=w.sixthpower_mix(*(float(r[k]) for k in ('epsilon_i','sigma_i','epsilon_j','sigma_j')))
            self.assertAlmostEqual(e,float(r['epsilon_cached']),places=12)
            self.assertAlmostEqual(s,float(r['sigma_cached']),places=12)
    def test_contact_and_sphere(self):
        for solid in ('ptfe','pmma','pet','ps'):
            s=self.db[solid]
            for m in self.db.values():
                angle=w.contact_angle(m,s)['angle_deg'];q=w.wetting_coordinates(m)
                for threshold in (15,90):
                    c,r=w.wettability_sphere(s,threshold)
                    self.assertEqual(angle<=threshold,np.linalg.norm(q-c)<=r+1e-10)
        self.assertAlmostEqual(w.contact_angle(self.db['water'],self.db['water'])['angle_deg'],0)
        self.assertGreater(w.contact_angle(self.db['water'],self.db['ptfe'])['angle_deg'],90)
    def test_eq9_eq10_same_geometry_factor(self):
        l=w.Material('l',15,10,5,100,50,8);s=w.Material('s',10,5,2,200,50,64)
        self.assertAlmostEqual(w.contact_angle(l,s,9)['angle_deg'],w.contact_angle(l,s,10)['angle_deg'])
    def test_hsp_signed_averaging(self):
        st=np.arange(0,200001,100); v=1000.;e=np.tile([-20.,-40.,0.],(len(st),1));e[st<=180000]=[-100.,-100.,-100.]
        r=w.hsp_from_energy(st,e,v);self.assertEqual(r['n_frames'],200);self.assertAlmostEqual(r['delta_d'],math.sqrt(20*w.KCAL_MOL_A3_TO_MPA/v));self.assertEqual(r['delta_h'],0)
        e[-200:,0]=1
        with self.assertRaises(ValueError):w.hsp_from_energy(st,e,v)
    def test_legacy_rms(self):
        st=np.arange(0,20001,100);d=np.ones((len(st),3))*[3,4,0];d[1::2,0]=5
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'sol3.txt';np.savetxt(p,np.column_stack([st,np.linalg.norm(d,axis=1),d]))
            r=w.hsp_from_sol3(p);self.assertAlmostEqual(r['delta_d'],math.sqrt(17));self.assertAlmostEqual(w.hsp_from_sol3(p,mode='arithmetic')['delta_d'],4)
    def test_geometry_analytic(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'one.xyz';p.write_text('1\nanalytic sphere\nC 0 0 0 1.5\n');a=w.geometry_from_xyz(p,probe=1.5,points=512)
            self.assertAlmostEqual(a['area_A2'],4*math.pi*9,places=9);self.assertAlmostEqual(a['volume_A3'],4*math.pi*27/3,places=9)
            p.write_text('2\nidentical spheres\nC 0 0 0 1.5\nC 0 0 0 1.5\n');b=w.geometry_from_xyz(p,probe=1.5,points=512);self.assertAlmostEqual(a['volume_A3'],b['volume_A3'])
            p.write_text('2\nnonoverlapping spheres\nC 0 0 0 1.5\nC 10 0 0 1.5\n');b=w.geometry_from_xyz(p,probe=1.5,points=8192);self.assertAlmostEqual(2*a['volume_A3'],b['volume_A3'],delta=.05)
    def test_contact_workbook(self):
        db=w.materials(w.DATA/'workbook_contact_materials.csv');r=w.contact_angle(w.find_material(db,'Water'),w.find_material(db,'PMMA'),beta=.6255)
        self.assertAlmostEqual(r['angle_deg'],79.70233976193263,places=10)
    def test_pair_data(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a.data';p.write_text('LAMMPS\n\nPair Coeffs # lj\n\n1 0.013 1.098 # H\n2 0.274 3.608 # O\n\nAtoms\n')
            self.assertEqual(w.mixing_commands(p),w.mixing_commands(w.DATA/'water_pair_coeffs.csv'))

if __name__=='__main__':unittest.main()
