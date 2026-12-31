"""Directory-only operator ledger can suggest synthetic tests, never model admission."""
from pathlib import Path
import tempfile
import json
import unittest
from tools import model_kernel_plan as p
from test_model_kernel_plan import file


def ledger(rows,complete=True,groups=1):
    return dict(operator_ledger_schema=1,operator_ledger_complete=complete,model_groups=groups,
                operator_evidence="directory-only-not-runtime-admission",resolved_revision="a"*40,operator_shapes=rows)

def row(role,wire,shape,layers,blockbytes):
    import math
    count=len(layers)
    return dict(role=role,type_id=wire,shape=shape,count=count,layers=layers,
                wire_bytes=math.prod(shape)//32*blockbytes*count,unknown_tensors=0)


class Ledger(unittest.TestCase):
    def test_same_shape_triplet_and_dense_grouping_without_any_payload(self):
        rows=[row("ffn_gate",8,[2048,1024],[0,1],34),row("ffn_up",8,[2048,1024],[0,1],34),
              row("ffn_down",8,[1024,2048],[0,1],34),row("attn_q",2,[2048,512],[0,1],18)]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);report=root/"remote.json";report.write_text(json.dumps(ledger(rows)))
            local=[]
            for item in rows:
                for layer in item["layers"]:
                    local.append((f"blk.{layer}.{item['role']}.weight",item["shape"],item["type_id"],item["wire_bytes"]//item["count"]))
            model=file(root/"local.gguf",local)
            actual=p.inventory(model)
            candidate=p.inventory_operator_ledgers([report,report])
            self.assertEqual(candidate["dense"],actual["dense"])
            self.assertEqual(candidate["native_ffn_triplets"],actual["native_ffn_triplets"])
            self.assertFalse(candidate["payload_verified"])
            self.assertFalse(candidate["model_supported"])
            self.assertFalse(candidate["release_gate_eligible"])
            self.assertEqual(candidate["duplicate_model_inputs"],[str(report)])
            model.unlink()
            self.assertEqual(p.inventory_operator_ledgers([report])["dense"],actual["dense"])

    def test_incomplete_multiple_groups_and_invalid_wire_bytes_are_refused(self):
        one=row("attn_q",2,[2048,512],[0],18)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"report.json"
            for obj in (ledger([one],False),ledger([one],groups=2),
                        ledger([{**one,"wire_bytes":1}]),
                        ledger([one,{**one,"shape":[2048,1024],"wire_bytes":2048*1024//32*18}])):
                f.write_text(json.dumps(obj))
                with self.assertRaises(ValueError):p.inventory_operator_ledgers([f])

    def test_ambiguous_broad_roles_and_unknown_wire_not_upgraded(self):
        rows=[row("unclassified",2,[2048,512],[0],18),
              dict(role="ffn_gate",type_id=987,shape=[2048,1024],count=1,layers=[0],wire_bytes=0,unknown_tensors=1)]
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"remote.json";f.write_text(json.dumps(ledger(rows)))
            plan=p.inventory_operator_ledgers([f])
            self.assertEqual(plan["dense"],[])
            self.assertEqual(plan["native_ffn_triplets"],[])
            self.assertTrue(plan["uncovered"])
            plan["exact_dense_limit"]=4
            self.assertEqual(p.dense_steps(plan,Path(d)/"native_dense_parity"),[])


if __name__=="__main__":unittest.main()
