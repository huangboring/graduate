import math
import unittest
from dataclasses import replace

import numpy as np
import torch

from observer_selection.features import compact_demand_features, compact_packet_features
from observer_selection.selector import ViewSelector, LocalEncoding
from observer_selection.types import Observation, Packet


def observation(frame=22):
    return Observation('T', frame*.05, np.tile([240.,330.],(13,1)), np.ones(13,bool),
                       np.array([100.,50.,300.,450.]), np.full(13,.72), frame_id=frame)


class CompactSelectorTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(6)

    def test_numeric_features_use_differences_and_frame_gaps_not_seconds(self):
        now = observation()
        old = replace(now, frame_id=21, timestamp=1., xy=np.tile([232.,326.],(13,1)))
        values = compact_demand_features(now,old,13)
        self.assertEqual(values.shape,(71,))
        np.testing.assert_allclose(values[:5],[.1,.2,.72,.02,.01],atol=1e-6)
        np.testing.assert_allclose(values[-6:],[.5,.625,math.log1p(400),1,1,1],atol=1e-6)
        shifted_clock = compact_demand_features(replace(now,timestamp=5000.),replace(old,timestamp=-5.),13)
        np.testing.assert_array_equal(values,shifted_clock)
        missing = replace(now,valid=np.zeros(13,bool),xy=np.full((13,2),np.nan),confidence=np.full(13,np.nan))
        encoded = compact_demand_features(missing,old,13)
        np.testing.assert_array_equal(encoded[:65],0)
        self.assertEqual(list(encoded[-2:]),[0,0])
        packet = Packet('A','T',1.,now.xy,now.valid,now.bbox,now.confidence,{},frame_id=22)
        source = compact_packet_features(packet,18,13)
        np.testing.assert_allclose(source[:3],[.1,.2,.72],atol=1e-6)
        np.testing.assert_array_equal(source[-2:],[1,4])
        with self.assertRaisesRegex(ValueError,'frame_id'):
            compact_demand_features(replace(now,frame_id=None))
        with self.assertRaisesRegex(ValueError,'strictly precede'):
            compact_demand_features(now,now)
        mask=now.valid.copy();mask[2]=False
        with self.assertRaisesRegex(ValueError,'Compact encoding'):
            compact_demand_features(replace(now,valid=mask))

    def test_local_four_frame_encoding_keeps_true_predecessor(self):
        net = ViewSelector()
        observations = [replace(observation(i),xy=observation(i).xy+i*i) for i in range(1,8)]
        full = net.encode_local(observations)
        recent = net.encode_local(observations[-5:])
        torch.testing.assert_close(full.current,recent.current)
        torch.testing.assert_close(full.context,recent.context)
        expected = []
        for i in range(3,7):
            x = compact_demand_features(observations[i],observations[i-1],13)
            expected.append(net.local_encoder(net.tensor(x,71,'x')))
        output,_ = net.local_gru(torch.stack(expected)[None])
        torch.testing.assert_close(full.context,output[0,-1])
        one = net.encode_local(observations[-1:])
        self.assertFalse(torch.allclose(full.current,one.current))  # missing predecessor alters delta

    def test_batched_subset_attention_matches_individual_retained_sets(self):
        net = ViewSelector()
        local = LocalEncoding(torch.randn(64,requires_grad=True),torch.randn(64,requires_grad=True))
        memories = [torch.randn(64,requires_grad=True) for _ in range(3)]
        geometry = [np.arange(9,dtype='f4')/9 for _ in memories]
        ages = [1,6,30]
        calls = []
        handle = net.query_projection.register_forward_hook(lambda *args:calls.append(1))
        output = net.score_subsets(local,memories,geometry,ages)
        handle.remove()
        self.assertEqual(len(calls),1)
        self.assertEqual(output.logits.shape,(8,))
        for index,mask in enumerate(output.masks.tolist()):
            ids = [i for i,take in enumerate(mask) if take]
            alone = net.score_subsets(local,[memories[i] for i in ids],
                [geometry[i] for i in ids],[ages[i] for i in ids])
            torch.testing.assert_close(output.logits[index],alone.logits[-1],atol=1e-6,rtol=1e-5)
        changed = net.score_subsets(local,[h*100 for h in memories],geometry,ages)
        torch.testing.assert_close(output.logits[0],changed.logits[0])
        output.logits.square().sum().backward()
        for name,param in net.named_parameters():
            if name.startswith(('query_projection','key_projection','value_projection','ffn','shared_head','source_projection')):
                self.assertIsNotNone(param.grad,name)
                self.assertTrue(torch.isfinite(param.grad).all(),name)
        self.assertTrue(all(h.grad is not None for h in memories))
        self.assertIsNotNone(local.current.grad)
        self.assertIsNotNone(local.context.grad)

    def test_source_permutation_changes_only_subset_indices(self):
        net = ViewSelector()
        local = LocalEncoding(torch.randn(64),torch.randn(64))
        memories = [torch.randn(64) for _ in range(4)]
        geometry = [np.zeros(9) for _ in memories]
        ages = [1,2,3,4]
        first = net.score_subsets(local,memories,geometry,ages)
        order = [2,0,3,1]
        second = net.score_subsets(local,[memories[i] for i in order],geometry,[ages[i] for i in order])
        for index,mask in enumerate(second.masks.tolist()):
            old_index = sum(1 << order[j] for j,take in enumerate(mask) if take)
            torch.testing.assert_close(second.logits[index],first.logits[old_index],atol=1e-6,rtol=1e-5)
        with self.assertRaises(ValueError):
            net.score_subsets(local,memories,geometry,[1,2,3,-1])


if __name__ == '__main__':
    unittest.main()
