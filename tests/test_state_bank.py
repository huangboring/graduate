"""Pre-acquisition causality, per-ID updates and past-only reconstruction."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from observer_selection.rollout import Rollout
from observer_selection.selection import SelectionConfig, choose_subset, masks_for
from observer_selection.selector import SubsetScores, ViewSelector
from observer_selection.state_bank import SourceStateBank
from observer_selection.reconstruction import ReconstructionHistory
from observer_selection.subset_training import SubsetTargetCache, ranking_loss
from test_scorer_experiments import fixture_frames, TinyReconstructor


class StateAndFrameTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6);torch.set_num_threads(2)
        self.net=ViewSelector();self.frames=fixture_frames(5)

    def data(self,frames=None):
        frames=frames or self.frames
        model=TinyReconstructor()
        sparse,truth,rotations=model.load_tracking(None,None,list(range(len(frames))))
        return (frames,list(range(1,len(frames)+1)),dict.fromkeys(['local',*frames[0].candidates],(640,480)),
                set(frames[0].candidates),'local',sparse,truth,rotations),model

    def test_bank_updates_only_one_id_and_separates_camera_from_memory(self):
        bank=SourceStateBank('T');packets=self.frames[0].packets
        bank.update_many(packets.values(),packets,1,self.net)
        old=bank.records.copy();camera=bank.cameras.copy()
        packet=self.frames[1].packets['cam02']
        bank.update_many([packet],['cam02'],2,self.net)
        self.assertIs(bank.records['cam01'],old['cam01'])
        self.assertIs(bank.cameras['cam01'],camera['cam01'])
        self.assertEqual(bank.records['cam02'].last_frame,2)
        self.assertFalse(hasattr(bank.records['cam02'],'intrinsics'))
        self.assertEqual(bank.ages(['cam02'],5),[3])
        # An acquired image without a target is still a new observation.
        missing=replace(self.frames[2].packets['cam02'],valid=np.zeros(13,bool),
                        xy=np.full((13,2),np.nan),confidence=np.full(13,np.nan))
        bank.update_many([missing],['cam02'],3,self.net)
        self.assertEqual(bank.records['cam02'].last_frame,3)
        self.assertFalse(torch.allclose(bank.records['cam02'].memory,old['cam02'].memory))
        bank.detach();self.assertIsNone(bank.records['cam02'].memory.grad_fn)

    def test_bad_response_cannot_partially_commit_memory_or_camera(self):
        bank=SourceStateBank('T');packets=self.frames[0].packets
        bank.update_many(packets.values(),packets,1,self.net)
        before=bank.records.copy();cameras=bank.cameras.copy()
        good=self.frames[1].packets['cam01']
        for bad in [replace(self.frames[1].packets['cam02'],target_id='wrong'),
                    replace(self.frames[1].packets['cam02'],confidence=None)]:
            with self.assertRaises(ValueError):
                bank.update_many([good,bad],['cam01','cam02'],2,self.net)
            for source in before:
                self.assertIs(bank.records[source],before[source])
                self.assertIs(bank.cameras[source],cameras[source])

    def test_score_reads_old_memory_and_current_packets_cannot_leak(self):
        original=self.net.score_subsets
        observed=[];memories=[]
        def score(*args):
            output=original(*args)
            observed.append(output.logits.detach().clone())
            memories.append([q.detach().clone() for q in args[1]])
            # Choose only cam01, with no refresh side effects.
            logits=torch.full_like(output.logits,-1.);logits[1]=1.
            return SubsetScores(output.masks,logits)
        self.net.score_subsets=score
        def run(frames):
            data,_=self.data(frames)
            rollout=Rollout(self.net,frames,'local',data[6][:,15],data[7],data[2],data[3],SelectionConfig())
            old=rollout.bank.records.copy()
            step=rollout.step(frames[1],1)
            return step,old,rollout
        first,old,before=run(self.frames)
        self.assertEqual(first.selected,('cam01',))
        torch.testing.assert_close(memories[0][0],old['cam01'].memory)
        self.assertIs(before.bank.records['cam02'],old['cam02'])
        changed=list(self.frames)
        changed[1]=replace(changed[1],packets={s:(p if s=='cam01' else replace(p,
            xy=np.full((13,2),1e8),payload={'camera_to_world':np.zeros((4,4)),'intrinsics':np.eye(3)}))
            for s,p in changed[1].packets.items()})
        second,_,after=run(changed)
        torch.testing.assert_close(observed[0],observed[1])
        np.testing.assert_array_equal(first.points,second.points)
        for source in before.bank.records:
            torch.testing.assert_close(before.bank.records[source].memory,after.bank.records[source].memory)
        updated=before.bank.records['cam01'].memory.detach().clone()
        before.step(self.frames[2],2)
        torch.testing.assert_close(memories[-1][0],updated)

    def test_highest_subset_tie_order_and_no_forced_revisit(self):
        masks=torch.as_tensor(masks_for(2))
        selected,index=choose_subset(torch.tensor([0.,4.,2.,1.]),masks,('a','b'))
        self.assertEqual((selected,index),(('a',),1))
        selected,index=choose_subset(torch.zeros(4),masks,('a','b'))
        self.assertEqual((selected,index),((),0))
        selected,index=choose_subset(torch.tensor([0.,1.,2.,5.]),masks,('a','b'))
        self.assertEqual(selected,('a','b'))

    def test_later_scores_train_the_earlier_source_memory_encoder(self):
        data,_=self.data()
        rollout=Rollout(self.net,data[0],'local',data[6][:,15],data[7],data[2],data[3],SelectionConfig())
        rollout.step(self.frames[1],1)
        logits=rollout.latest_subsets.logits
        ranking_loss(logits,torch.linspace(.12,.06,len(logits))).backward()
        for parameter in (self.net.source_encoder[0].weight,self.net.source_gru.weight_ih,
                          self.net.local_encoder[0].weight,self.net.local_gru.weight_ih_l0):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(float(parameter.grad.abs().sum()),0.)

    def test_ranking_loss_matches_equations_and_learns_nonadditive_preference(self):
        errors=torch.tensor([.10,.07,.09,.08])
        logits=torch.zeros(4,requires_grad=True)
        target=((errors[1]-errors[0])/.01).sigmoid()
        expected=torch.nn.functional.binary_cross_entropy_with_logits(logits[0]-logits[1],target)
        self.assertTrue(torch.isfinite(expected))
        optimiser=torch.optim.Adam([logits],lr=.1)
        for _ in range(80):
            optimiser.zero_grad();loss=ranking_loss(logits,errors,.01);loss.backward();optimiser.step()
        self.assertEqual(int(logits.argmax()),1)
        a,b=torch.triu_indices(4,4,1)
        direct=torch.nn.functional.binary_cross_entropy_with_logits(logits[a]-logits[b],
            ((errors[b]-errors[a])/.01).sigmoid())
        torch.testing.assert_close(loss.detach(),ranking_loss(logits.detach(),errors,.01),atol=.001,rtol=.01)
        torch.testing.assert_close(direct,ranking_loss(logits,errors,.01))
        extreme=ranking_loss(torch.tensor([1000.,-1000.],requires_grad=True),torch.tensor([.1,.1]))
        self.assertTrue(torch.isfinite(extreme))

    def test_counterfactuals_share_actual_past_and_cache_depends_on_it(self):
        data,model=self.data()
        history=ReconstructionHistory(data,model)
        alternatives=np.zeros((16,13,3),'f4');alternatives[1]=1
        states=np.full((16,13),2,'u1')
        inputs=history.inputs(1,alternatives,states)
        np.testing.assert_array_equal(inputs[2][0,:-1],inputs[2][1,:-1])
        np.testing.assert_array_equal(inputs[2][0,-1],alternatives[0])
        np.testing.assert_array_equal(inputs[2][1,-1],alternatives[1])
        # Future tracking cannot affect a last-frame prediction at index 1.
        with torch.no_grad():
            first=history.predict(1,alternatives[:1],states[:1])
            data[5][2:]=999.;data[6][2:]=999.
            second=history.predict(1,alternatives[:1],states[:1])
        torch.testing.assert_close(first,second)
        with tempfile.TemporaryDirectory() as tmp:
            cache=SubsetTargetCache(Path(tmp),'adapter','replay',4)
            cache.measure(data,history,1,masks_for(4))
            cache.measure(data,history,1,masks_for(4))
            self.assertEqual((cache.hits,cache.misses),(1,1))
            history.points[0]=history.points[0]+.1
            cache.measure(data,history,1,masks_for(4))
            self.assertEqual(cache.misses,2)
            with self.assertRaisesRegex(ValueError,'cache differs'):
                SubsetTargetCache(Path(tmp),'different','replay')


if __name__=='__main__':
    unittest.main()
