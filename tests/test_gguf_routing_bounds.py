from tools.gguf_routing_bounds import estimate
import unittest

class RoutingBounds(unittest.TestCase):
    def report(self):
        return dict(model_groups=1,wire_exact=True,roles={'routed gate':{'Q4':{'bytes':300}},'routed up':{'Q4':{'bytes':300}},'routed down':{'Q4':{'bytes':300}},'attention':{'F16':{'bytes':200}}},
                    routing_layers={'0':dict(expert_count=100,experts_used=4,routed_wire_bytes=600,complete=True),
                                    '1':dict(expert_count=10,experts_used=5,routed_wire_bytes=300,complete=True)})
    def test_unequal_layers_and_saturating_union(self):
        r=estimate(self.report(),ram_gbs=100,vram_gbs=500,expert_hit=.5,tokens_per_pass=4,expert_union=4)
        self.assertEqual(r['routed_logical_wire_bytes_per_pass'],396)
        self.assertEqual(r['recognized_dense_wire_bytes_per_pass'],200)
        self.assertGreater(r['optimistic_tok_s'],0)
    def test_unknown_or_unclassified_does_not_invent_speed(self):
        r=self.report();r['roles']['unclassified']={'unknown':{'bytes':100}};r['wire_exact']=False
        self.assertIsNone(estimate(r,ram_gbs=2,vram_gbs=3)['optimistic_tok_s'])
        self.assertIsNotNone(estimate(r,ram_gbs=2,vram_gbs=3,allow_incomplete=True)['optimistic_tok_s'])
        r['routing_layers']['0']['complete']=False
        with self.assertRaises(ValueError):estimate(r,ram_gbs=2,vram_gbs=3,allow_incomplete=True)
