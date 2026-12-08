import unittest
import numpy as np
from observer_selection.triangulation import camera_geometry, _sector


class GeometryTests(unittest.TestCase):
    def camera(self, position=(0.,0.,0.), cx=319.5):
        m=np.eye(4)
        m[:3,:3]=[[1,0,0],[0,0,1],[0,-1,0]]  # forward world +Y, vertical world +Z
        m[:3,3]=position
        k=np.array([[600.,0,cx],[0,600.,239.5],[0,0,1.]])
        return m,k

    def test_positions_overlap_and_full_axis_dot_are_distinct(self):
        local=self.camera((1.,2.,3.));source=self.camera((1.,2.,3.))
        g=camera_geometry(local,source,(640,480),(640,480),5.)
        np.testing.assert_allclose(g[:6],[.2,.4,.6,.2,.4,.6],atol=1e-6)
        np.testing.assert_allclose(g[6:],[1.,1.,1.],atol=1e-6)
        moved=self.camera((3.,2.,3.))
        other=camera_geometry(local,moved,(640,480),(640,480),5.)
        self.assertNotEqual(g[3],other[3])
        self.assertLess(other[6],1.)
        self.assertEqual(other[7],1.)

    def test_image_edge_rays_keep_asymmetric_principal_point(self):
        camera=self.camera(cx=100.)
        polygon=_sector(camera,(640,480),5.)
        offsets=polygon[[1,-1]]-polygon[0]
        slopes=offsets[:,0]/offsets[:,1]
        np.testing.assert_allclose(sorted(slopes),[-100/600,539/600],atol=1e-8)

    def test_vertical_axis_marks_sector_unavailable_but_keeps_positions(self):
        m,k=self.camera((1.,2.,3.));m[:3,:3]=np.eye(3)
        g=camera_geometry((m,k),self.camera((4.,5.,6.)),(640,480),(640,480))
        self.assertEqual(g[6],0.)
        self.assertEqual(g[8],0.)
        np.testing.assert_allclose(g[:6],[.2,.4,.6,.8,1.,1.2],atol=1e-6)


if __name__=='__main__':
    unittest.main()
