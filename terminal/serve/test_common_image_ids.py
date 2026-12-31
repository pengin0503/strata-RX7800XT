"""Cross-backend prompt expansion shared by inference and the token inspection API."""
from unittest import TestCase, mock
from serve import server as s


class CommonImageIds(TestCase):
    def test_offsets_match_direct_reference_including_truncation_and_literal_pads(self):
        import random
        rng = random.Random(80241)
        for _ in range(400):
            ids = rng.choices(range(10), k=rng.randrange(300))
            n = sum(a == 8 and b == 9 for a, b in zip(ids, ids[1:]))
            counts = [rng.randrange(21) for i in range(n)]
            tok, expected, k = mock.Mock(), [], 0
            tok.encode.return_value = [21, 22]
            for i, t in enumerate(ids):
                if t == 9 and i and ids[i-1] == 8:
                    expected.extend([9] * counts[k])
                    k += 1
                elif t == 9:
                    expected.extend([21, 22])
                else:
                    expected.append(t)
            entries = [(None, n) for n in counts]
            self.assertEqual(s._expand_picture_ids(ids, 9, 8, entries, tok), expected)
            self.assertEqual(tok.encode.call_count, int(any(t == 9 and (not i or ids[i-1] != 8)
                                                            for i, t in enumerate(ids))))
            for off in (entries[:-1] if entries else None, entries + [(None, 1)]):
                if off is not None:
                    with self.assertRaisesRegex(ValueError, "images do not match"):
                        s._expand_picture_ids(ids, 9, 8, off, tok)

    def test_large_runs_and_identity_keep_independent_storage(self):
        tok = mock.Mock()
        ids = [1] * 8191 + [8, 9] + [0] * 16500
        out = s._expand_picture_ids(ids, 9, 8, [(None, 1048580)], tok)
        self.assertEqual(len(out), len(ids) - 1 + 1048580)
        self.assertEqual(out.count(9), 1048580)
        self.assertIsNot(s._expand_picture_ids(ids, 9, 8, [(None, 1)], tok), ids)
        tok.encode.assert_not_called()

    def test_scheme_checks_keep_local_and_network_classification(self):
        urls = ("HTTP://", "HtTpS://mixed.EXAMPLE/", "DATA:IMAGE/PNG;base64," + "A" * 32768,
                "htTpS:/", "hτtp://", "/tmp/HTTPS://x", r"C:\images\x")
        for accepted in (("http://", "https://"), ("data:", "http://", "https://")):
            for u in urls:
                self.assertEqual(s._image_scheme_prefix(u).startswith(accepted), u.lower().startswith(accepted))
