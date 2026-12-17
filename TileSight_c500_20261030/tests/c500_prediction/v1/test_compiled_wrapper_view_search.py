import unittest

from tilesight.c500_prediction.compiler_frontend.families.compiled import _wrapper_view_functions


class CompiledWrapperViewSearchTests(unittest.TestCase):
    def test_closed_wrapper_chain_is_found(self):
        operator = '''\
def _eager_forward(self, input, other):
    return kernel(input, other)
'''
        kernel = '''\
def forward(self, a, b):
    return self._compiled_fn(_flat(a), _flat(b))
'''
        flatten = '''\
def _flat(t):
    return t.reshape(-1)
'''
        forwards, compiled, flats = _wrapper_view_functions(operator, kernel, flatten)
        self.assertEqual([fn.name for fn in forwards], ['_eager_forward'])
        self.assertEqual([fn.name for fn in compiled], ['forward'])
        self.assertEqual([fn.name for fn in flats], ['_flat'])

    def test_wrong_call_shape_is_a_domain_miss_not_name_error(self):
        operator = '''\
def _eager_forward(self, input, other):
    return kernel(other, input)
'''
        kernel = '''\
def forward(self, a, b):
    return self._compiled_fn(a, _flat(b))
'''
        flatten = '''\
def _flat(t):
    return t.reshape(1)
'''
        forwards, compiled, flats = _wrapper_view_functions(operator, kernel, flatten)
        self.assertEqual((forwards, compiled, flats), ((), (), ()))

    def test_ambiguous_wrapper_candidates_are_preserved_for_caller_rejection(self):
        operator = '''\
def _eager_forward(self, input, other):
    return kernel(input, other)
def second(self, input, other):
    return kernel(input, other)
'''
        kernel = '''\
def forward(self, a, b):
    return self._compiled_fn(_flat(a), _flat(b))
'''
        flatten = '''\
def _flat(t):
    return t.reshape(-1)
'''
        forwards, compiled, flats = _wrapper_view_functions(operator, kernel, flatten)
        self.assertEqual(len(forwards), 2)
        self.assertEqual(len(compiled), 1)
        self.assertEqual(len(flats), 1)


if __name__ == '__main__':
    unittest.main()
