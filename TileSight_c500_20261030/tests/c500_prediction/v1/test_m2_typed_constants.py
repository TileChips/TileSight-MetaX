"""Typed IR numerical fixtures only, not new operator shapes or hardware tests."""
import unittest,struct,math
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.compiler_frontend.cpu_memory_audit import value
class TypedConstantTests(unittest.TestCase):
    def test_fp16_literal_rounds_before_dependent_math(self):
        x=Expr('const','fp16',value=1.0001);minus=Expr('const','fp16',value=-1.);self.assertEqual(value(x,{},None),struct.unpack('<e',struct.pack('<e',1.0001))[0]);self.assertEqual(value(Expr('add','fp16',(x,minus)),{},None),0.)
    def test_fp32_literal_uses_binary32_precision(self):self.assertEqual(value(Expr('const','fp32',value=1.00000001),{},None),struct.unpack('<f',struct.pack('<f',1.00000001))[0])
    def test_bf16_literal_uses_high_word_with_RNE(self):
        x=1.001;bits=struct.unpack('<I',struct.pack('<f',x))[0];rounded=(bits+32767+((bits>>16)&1))&0xffff0000;self.assertEqual(value(Expr('const','bf16',value=x),{},None),struct.unpack('<f',struct.pack('<I',rounded))[0])
    def test_fp64_fraction_not_truncated_to_integer(self):self.assertEqual(value(Expr('add','fp64',(Expr('const','fp64',value=.25),Expr('const','fp64',value=.5))),{},None),.75)
    def test_typed_negative_zero_is_retained(self):self.assertEqual(math.copysign(1.,value(Expr('const','fp16',value=-0.),{},None)),-1.)
