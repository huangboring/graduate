import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from observer_selection.fit_triangulated import train
from observer_selection.replay import ReplayFrame
from observer_selection.scorer_experiments import restrict_sources
from observer_selection.types import Observation, Packet


def fixture_frames(count=7):
    point = np.array([.2, .1, 4.], dtype='f4')
    k = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], dtype='f4')
    frames = []
    for i in range(count):
        local = np.eye(4)
        xy = np.tile((k@point)[:2]/point[2], (13, 1))
        obs = Observation('T', i*.05, xy, np.ones(13, bool), np.array([1, 1, 640, 480]),
            np.ones(13), backend_context={'local_camera_to_world': local, 'local_intrinsics': k}, frame_id=i+1)
        packets = {}
        for n in range(1, 5):
            camera = np.eye(4); camera[0, 3] = n*.5
            p = k@(point-camera[:3, 3])
            packets[f'cam{n:02}'] = Packet(f'cam{n:02}', 'T', i*.05,
                np.tile(p[:2]/p[2], (13, 1)), obs.valid, obs.bbox, obs.confidence,
                {'camera_to_world': camera, 'intrinsics': k}, frame_id=i+1)
        frames.append(ReplayFrame(obs, tuple(packets), {}, packets, None, None, 'world'))
    return frames


class TinyReconstructor:
    window, device = 3, 'cpu'

    def __init__(self, *args):
        self.adapter = torch.nn.Linear(39, 66)

    def load_tracking(self, sequence, target, ids):
        return (np.zeros((len(ids), 54), 'f4'), np.tile([.2, .1, 4.], (len(ids), 22, 1)).astype('f4'),
                np.tile(np.eye(3), (len(ids), 1, 1)))

    def reconstruct(self, sparse, head, values, *args):
        return self.adapter(torch.tensor(values.reshape(3, 39))).reshape(3, 22, 3)


class TrainingIntegrationTest(unittest.TestCase):
    def test_train_resume_freeze_transfer_and_new_cache_contract(self):
        torch.set_num_threads(2)
        frames = fixture_frames(8)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); prepared = root/'prepared'; prepared.mkdir()
            sequence = root/'scene'/'sequence'; sequence.mkdir(parents=True)
            (prepared/'manifest.json').write_text(json.dumps({'scene_id':'scene','sequence_id':'sequence',
                'requester_id':'local','target_id':'T'}),encoding='utf-8')
            (prepared/'replay.npz').write_bytes(b'replay fixture')
            for source in ['local', *frames[0].candidates]:
                pair=prepared/source;pair.mkdir()
                (pair/'meta.json').write_text(json.dumps({'raw_frame_ids':list(range(1,9))}),encoding='utf-8')
                np.savez(pair/'observer.npz',observer_img_size=np.array([640,480]))
            official=root/'official.pt';official.write_bytes(b'fixture weights')
            common=dict(prepared=prepared,sequence=sequence,repo=root,checkpoint=official,
                device='cpu',epochs=1,render=False,sources=['cam01','cam02'],save_every=1,
                label_stride=1,chunk_size=3,batch_size=4)
            with patch('observer_selection.fit_triangulated.SingleExo',TinyReconstructor), \
                 patch('observer_selection.fit_triangulated.load_sequence',return_value=frames), \
                 patch('observer_selection.preparation_quality.check_preparation',return_value={}):
                base=root/'adapter';train(output=base,stage='adapter',**common)
                vsas=root/'vsas';train(output=vsas,adapter_from=base,**common)
                train(output=vsas,adapter_from=base,**dict(common,epochs=2,resume=True))
                state=torch.load(vsas/'checkpoint.pt',weights_only=True)
                self.assertEqual(state['epoch'],2)
                self.assertEqual(len(state['history']),2)
                self.assertIn('rank_loss',state['history'][0])
                frozen=torch.load(base/'checkpoint.pt',weights_only=True)['adapter']
                for name,tensor in frozen.items():
                    torch.testing.assert_close(tensor,state['adapter'][name])
                trace=json.loads((vsas/'frame_trace.json').read_text())
                self.assertEqual(len(trace),7)
                self.assertIn('source_frame_ages_before',trace[0])
                self.assertEqual(len(trace[0]['subset_scores']),4)
                self.assertNotIn('refresh',trace[0])
                self.assertTrue((vsas/'predictions.npz').is_file())
                with self.assertRaisesRegex(ValueError,'Resume config'):
                    train(output=vsas,adapter_from=base,**dict(common,resume=True,tau_mm=20.))
                out=vsas/'epoch_0002/transfer34'
                train(output=out,**dict(common,sources=['cam03','cam04'],evaluate_from=vsas/'epoch_0002'))
                result=json.loads((out/'camera_transfer.json').read_text())
                self.assertEqual(result['sources'],['cam03','cam04'])
                self.assertEqual(len(result['methods']),4)
                self.assertFalse((out/'checkpoint.pt').exists())
                from observer_selection.scorer_report import report
                report(root)
                self.assertGreater((root/'comparison.png').stat().st_size,1000)
                # Whole-sequence split leakage must stop before any training.
                split=root/'split.json'
                entry={'prepared':str(prepared),'sequence':str(sequence)}
                split.write_text(json.dumps({'train':[entry],'validation':[entry]}))
                with self.assertRaisesRegex(ValueError,'split by full sequence'):
                    train(output=root/'bad_split',split_config=split,adapter_from=base,**common)

    def test_preflight_and_validation_choose_best_not_last(self):
        frames=fixture_frames(5)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            entries={}
            for split in ('train','validation'):
                prepared=root/split;prepared.mkdir()
                sequence=root/'scene'/split;sequence.mkdir(parents=True)
                (prepared/'manifest.json').write_text(json.dumps({'scene_id':'scene','sequence_id':split,
                    'requester_id':'local','target_id':'T'}))
                (prepared/'replay.npz').write_bytes(split.encode())
                for source in ['local',*frames[0].candidates]:
                    pair=prepared/source;pair.mkdir()
                    (pair/'meta.json').write_text(json.dumps({'raw_frame_ids':list(range(1,6))}))
                    np.savez(pair/'observer.npz',observer_img_size=np.array([640,480]))
                entries[split]=[{'prepared':str(prepared),'sequence':str(sequence)}]
            config=root/'splits.json';config.write_text(json.dumps(entries))
            official=root/'official.pt';official.write_bytes(b'official fixture')
            common=dict(prepared=root/'train',sequence=root/'scene/train',repo=root,checkpoint=official,
                device='cpu',epochs=1,render=False,sources=['cam01','cam02'],save_every=1,
                label_stride=1,chunk_size=2,batch_size=2,split_config=config,validation_every=1)
            with patch('observer_selection.fit_triangulated.SingleExo',TinyReconstructor), \
                 patch('observer_selection.fit_triangulated.load_sequence',return_value=frames), \
                 patch('observer_selection.preparation_quality.check_preparation',return_value={}):
                probe=root/'probe'
                train(output=probe,stage='adapter',check_only=True,**common)
                self.assertFalse(probe.exists())
                base=root/'adapter';train(output=base,stage='adapter',**common)
                run=root/'vsas'
                with patch('observer_selection.fit_triangulated._evaluate_many',side_effect=[(90.,[]),(120.,[])]):
                    train(output=run,adapter_from=base,**dict(common,epochs=2))
                self.assertEqual(torch.load(run/'best.pt',weights_only=True)['epoch'],1)
                self.assertEqual(torch.load(run/'checkpoint.pt',weights_only=True)['epoch'],2)
                self.assertTrue((run/'validation_metrics.json').is_file())
                selected=json.loads((run/'evaluated_checkpoint.json').read_text())
                self.assertTrue(selected['path'].endswith('best.pt'))


if __name__ == '__main__':
    unittest.main()
