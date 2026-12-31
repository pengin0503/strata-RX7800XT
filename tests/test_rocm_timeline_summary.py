import hashlib
import io
import random
import tempfile
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from rocm_timeline_summary import summarize, summarize_file


class TimelineTest(unittest.TestCase):
    def test_resource_peaks_respect_window_agent_and_kernel(self):
        header = 'Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Scratch_Size,VGPR_Count,LDS_Block_Size\n'
        rows = ('1,A,0,20,8,64,1024\n1,A,10,15,0,96,512\n1,B,10,11,0,32,0\n'
                '2,A,10,11,16,192,2048\n1,A,20,30,32,256,4096\n')
        result = summarize(io.StringIO(header + rows), '1', 10, 20, resources=True)
        self.assertEqual(result['kernels']['A']['resource_max'],
                         {'VGPR_Count': 96, 'LDS_Block_Size': 1024, 'Scratch_Size': 8})
        self.assertEqual(result['kernels']['B']['resource_max']['Scratch_Size'], 0)
        self.assertNotIn('resource_max', summarize(io.StringIO(header + rows), '1', 10, 20)['kernels']['A'])
        for invalid in (header.replace('Scratch_Size', 'other'), header.replace('Scratch_Size', 'VGPR_Count'),
                        header + '1,A,10,11,,32,0\n'):
            with self.assertRaises(ValueError):
                summarize(io.StringIO(invalid + rows), '1', 10, 20, resources=True)

    def test_overlap_and_clipping(self):
        result = summarize(io.StringIO('Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n'
                            '1,A,90,120\n1,B,110,130\n1,A,140,170\n2,C,100,160\n'), '1', 100, 160)
        self.assertEqual(result['kernel_busy_ns'], 50)
        self.assertEqual(result['kernel_overlap_ns'], 10)
        self.assertEqual(result['uncovered_ns'], 10)
        self.assertEqual(result['summed_kernel_ns'], 60)
        self.assertEqual(result['kernels']['A']['exclusive_ns'], 30)
        self.assertEqual(result['kernels']['B']['exclusive_ns'], 10)

    def test_reordered_header_and_quoted_kernel(self):
        result = summarize(io.StringIO('End_Timestamp,Agent_Id,Start_Timestamp,Foo,Kernel_Name\n'
                                       '17,1,10,x,"fn<a,b>"\n\n'), '1', 0, 20)
        self.assertEqual(result['kernels']['fn<a,b>']['exclusive_ns'], 7)

    def test_same_kernel_overlapping(self):
        r = summarize(io.StringIO('Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n'
                                  '1,A,0,20\n1,A,10,30\n'), '1', 0, 30)
        self.assertEqual(r['kernel_overlap_ns'], 10)
        self.assertEqual(r['kernels']['A']['exclusive_ns'], 20)
        self.assertEqual(r['kernels']['A']['summed_ns'], 40)

    def test_unordered_overlaps_against_per_tick_oracle(self):
        # Exercise repeated kernel names, clipping, touching endpoints and
        # multi-way overlap, independently of the production sweep algorithm.
        rng = random.Random(194)
        for _ in range(100):
            rows = [(rng.choice("ABCD"), start, start + rng.randrange(1, 9))
                    for start in (rng.randrange(0, 40) for _ in range(16))]
            stream = io.StringIO('Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n' +
                                 ''.join(f'1,{name},{a},{b}\n' for name, a, b in rows))
            result = summarize(stream, '1', 3, 37)
            active = [[k for k, a, b in rows if a <= t < b] for t in range(3, 37)]
            self.assertEqual(result['kernel_busy_ns'], sum(bool(v) for v in active))
            self.assertEqual(result['kernel_overlap_ns'], sum(len(v) > 1 for v in active))
            self.assertEqual(result['summed_kernel_ns'], sum(map(len, active)))
            for key, stats in result['kernels'].items():
                self.assertEqual(stats['exclusive_ns'], active.count([key]))
                self.assertEqual(stats['summed_ns'], sum(v.count(key) for v in active))

    def test_ordered_low_memory_path_matches_unordered(self):
        rng = random.Random(1701)
        header = 'Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp,VGPR_Count,LDS_Block_Size,Scratch_Size\n'
        for _ in range(100):
            rows = sorted([(rng.randrange(0,200), rng.randrange(1,30), rng.choice('ABCD'), rng.randrange(32,128))
                           for _ in range(100)])
            data = header + ''.join(f'1,{k},{a},{a+d},{v},1024,0\n' for a,d,k,v in rows)
            normal = summarize(io.StringIO(data), '1', 10, 190, resources=True)
            streamed = summarize(io.StringIO(data), '1', 10, 190, resources=True, ordered_start=True)
            self.assertEqual(normal, streamed)
        with self.assertRaisesRegex(ValueError, 'start timestamp order'):
            summarize(io.StringIO(header + '1,A,20,30,32,0,0\n1,B,1,7,32,0,0\n'), '1', 0, 40, ordered_start=True)

    def test_invalid_evidence(self):
        header = 'Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n'
        for row in ('1,A,9,3\n', '1,A,NaN,4\n', '1,A,2,2\n', '2,A,1,2\n', '1,A,20,30\n',
                    '1,A,2,7,9\n', '1,  ,2,7\n', '1,A,0_2,7\n', '1,A,2\n'):
            with self.subTest(row=row), self.assertRaises(ValueError):
                summarize(io.StringIO(header+row), '1', 0, 10)
        with self.assertRaises(ValueError):
            summarize(io.StringIO('Name,DurationNs\nA,4\n'), '1', 0, 10)

    def test_file_hash_binds_exact_csv_bytes(self):
        raw = b'\xef\xbb\xbfAgent_Id,Kernel_Name,Start_Timestamp,End_Timestamp\r\n1,A,0,20\r\n'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trace.csv'
            path.write_bytes(raw)
            result = summarize_file(path, '1', 0, 20)
        self.assertEqual(result['trace_sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(result['kernel_busy_ns'], 20)

    def test_touching_endpoints(self):
        r = summarize(io.StringIO('Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n'
                                  '1,A,0,10\n1,B,10,20\n'), '1', 0, 20)
        self.assertEqual(r['kernel_overlap_ns'], 0)
        self.assertEqual(r['uncovered_ns'], 0)

if __name__ == '__main__': unittest.main()
