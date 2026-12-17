import unittest

from tilesight.c500_prediction.compiler_frontend.parsers.static import maca_model, UnsupportedSyntax


def source(arena='buf_dyn_shmem'):
    return f'''\
extern "C" __global__ void __launch_bounds__(128, 1) core(half* a) {{
extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
void* a_shared = ((void*)((char*){arena} + 0));
void* b_shared = ((void*)((char*){arena} + 8192));
}}
'''


class MacaSharedArenaParserTests(unittest.TestCase):
    def test_static_views_into_one_declared_dynamic_arena_are_retained(self):
        parsed = maca_model(source())
        by_name = {x['buffer']: x for x in parsed['shared']}
        self.assertEqual(by_name['a_shared']['arena'], 'buf_dyn_shmem')
        self.assertEqual(by_name['a_shared']['byte_offset'], 0)
        self.assertEqual(by_name['b_shared']['arena'], 'buf_dyn_shmem')
        self.assertEqual(by_name['b_shared']['byte_offset'], 8192)
        self.assertEqual(by_name['buf_dyn_shmem']['kind'], 'dynamic_external')

    def test_pointer_view_from_another_arena_fails_closed(self):
        with self.assertRaisesRegex(UnsupportedSyntax, 'do not share one declared byte arena'):
            maca_model(source(arena='other_shared'))


if __name__ == '__main__':
    unittest.main()
