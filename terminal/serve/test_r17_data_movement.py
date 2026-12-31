"""Exact bounded API transport and RAM-only serving behaviour."""
import base64
import io
import unittest
from unittest.mock import patch
from serve import image_source as im

class DataMovement(unittest.TestCase):
    def test_base64_with_and_without_every_ascii_whitespace(self):
        want=bytes(range(256))*1024
        clean=base64.b64encode(want).decode()
        self.assertEqual(im._read_data("data:image/png;base64,"+clean),want)
        dirty=" \t\r\n\f\v".join(clean[i:i+4096] for i in range(0,len(clean),4096))
        self.assertEqual(im._read_data("data:image/png;base64,"+dirty),want)
        with self.assertRaises(ValueError):
            im._read_data("data:image/png;base64,"+clean[:20]+"\u00a0"+clean[20:])

    def test_response_declared_excess_rejected_before_read(self):
        class Body(io.BytesIO):
            length=1001
        body=Body(b"x"*1001)
        with self.assertRaises(OverflowError):
            im._read_response(body,1000)
        self.assertEqual(body.tell(),0)

    def test_streaming_excess_reads_at_most_one_extra_byte(self):
        body=io.BytesIO(b"x"*200000)
        with self.assertRaises(OverflowError):
            im._read_response(body,100000)
        self.assertEqual(body.tell(),100001)
        for n in (0,1,65535,65536,65537,100000):
            body=io.BytesIO(b"x"*n)
            self.assertEqual(im._read_response(body,n),b"x"*n)

    def test_short_declared_http_body_not_accepted(self):
        import http.client
        class Body(io.BytesIO):
            length=3
        body=Body(b"")
        with self.assertRaises(http.client.IncompleteRead):
            im._read_response(body,100)
