"""Проверки метрик и побайтовой совместимости Q5_0 с настоящим quantizer."""
import random
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from experiment import edit_counts, normalize, BIN
from q5_reference import quantize_block, dequantize_block


class MetricsTest(unittest.TestCase):
    def test_errors(self):
        self.assertEqual(edit_counts('а б в'.split(),'а г в д'.split()),
            dict(substitutions=1,deletions=0,insertions=1,errors=2,reference_units=3))
        self.assertEqual(edit_counts(['слово'],[])['deletions'],1)
        self.assertEqual(edit_counts([],['слово'])['insertions'],1)
        self.assertEqual(edit_counts(['а'],['а'])['errors'],0)

    def test_russian_normalization(self):
        self.assertEqual(normalize('Ёлка, ЕЩЁ! 2026.'),'елка еще 2026')

    def test_zero_block(self):
        self.assertEqual(dequantize_block(quantize_block([0.0]*32)),[0.0]*32)

    def test_real_native_quantizer(self):
        rng=random.Random(42)
        values=[rng.uniform(-2,2) for _ in range(32*100)]
        # Native quantizer reads FP16 weights, therefore round input first.
        data=struct.pack('<'+'e'*len(values),*values)
        values=struct.unpack('<'+'e'*len(values),data)
        expected=b''.join(quantize_block(values[i:i+32]) for i in range(0,len(values),32))
        name=b'encoder.test.weight'
        header=struct.pack('<12i',0x67676d6c,51866,1500,1280,20,32,448,1280,20,32,128,1)
        # Empty mel filter and tokenizer are sufficient for file-format conversion.
        header+=struct.pack('<3i',0,0,0)
        tensor=struct.pack('<5i',2,len(name),1,32,100)+name
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'in.bin';dst=Path(td)/'out.bin'
            src.write_bytes(header+tensor+data)
            p=subprocess.run([str(BIN/'quantize'),str(src),str(dst),'q5_0'],capture_output=True)
            self.assertEqual(p.returncode,0,p.stderr.decode())
            result=dst.read_bytes()
            self.assertEqual(result[len(header)+len(tensor):],expected)
            self.assertEqual(struct.unpack_from('<i',result,len(header)+8)[0],6)


if __name__=='__main__':unittest.main()
