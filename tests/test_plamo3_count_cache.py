from __future__ import annotations
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'terminal'))
try:
    from tools.strata_tokenizer import Plamo3Tokenizer, PromptEncoder
except ModuleNotFoundError as exc:
    if exc.name == 'regex':
        raise unittest.SkipTest('regex package required by the tokenizer') from exc
    raise

class TestPlamoChunkCache(unittest.TestCase):
    def make(self):
        tokens=['<|plamo:unk|>','<|plamo:bos|>','<|plamo:eos|>','<|plamo:pad|>','<|plamo:tag|>','hello','hel','lo',' ','世界','日本','語','aaaa','x']+[f'<0x{n:02X}>' for n in range(256)]
        rng=random.Random(89)
        return Plamo3Tokenizer(tokens,[rng.randrange(-20,20)/100 for _ in tokens],[3]*5+[1]*9+[6]*256)
    def test_count_matches_exact_ids_and_prompt_cache(self):
        a,b=self.make(),self.make();a.PIECE_CACHE_MAX=0
        rng=random.Random(93)
        for _ in range(500):
            text=''.join(rng.choice(['hello','世界','日本語','  ','aaaa','😀','<|plamo:tag|>','x','\n']) for _ in range(rng.randrange(1,30)))
            plain=[(1,min(5,len(text)))]
            ids=a.encode(text,True,plain)
            self.assertEqual(b.encode_count(text,True,plain),len(ids))
            self.assertEqual(b.encode(text,True,plain),ids)
        p=PromptEncoder(b)
        s='<|plamo:tag|>hello  世界'
        self.assertEqual(p.count(s),len(p.encode(s)))
        self.assertEqual(p.count(s+'  日本語'),len(p.encode(s+'  日本語')))
    def test_cache_size_and_mutation_isolation(self):
        tok=self.make();tok.PIECE_CACHE_MAX=2
        a=tok.encode('hello  世界');a.clear() # returned IDs never mutate cached tuples
        self.assertEqual(tok.encode_count('hello  世界'),len(tok.encode('hello  世界')))
        for text in ['x','日本','hello','世界','語']:tok.encode(text)
        self.assertLessEqual(len(tok._segment_cache),2)
        tok.clear_caches();self.assertEqual(len(tok._segment_cache),0)
        tok.encode_count('x'*129);self.assertFalse(tok._segment_cache)
