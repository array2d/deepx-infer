import unittest

from rwkernel.copy_audit import native_sites, tile_sites


class TransferWarnings(unittest.TestCase):
    def test_alias_and_extern(self):
        code = """from tilelang.language import copy as move
import tilelang.language as T
move(a, b)
T.copy(b, a)
T.call_extern("handle", "tl::cp_async_gs_conditional<16>", dst, src)
alias = T.copy
alias(src, dst)
"""
        self.assertEqual({line for line, _, _ in tile_sites(code)}, {3, 4, 5, 7})

    def test_load_store_and_computation(self):
        code = """def kernel():
    y[i] = x[i]
    v = x[i]
    z[j] = T.Cast("bfloat16", v)
    z[j] = x[j] + y[j]
    v = 0
    z[i] = v
"""
        self.assertEqual({line for line, _, _ in tile_sites(code)}, {2, 4})

    def test_native_and_inline_launchers(self):
        code = """cudaMemcpyAsync(d, s, bytes, kind, stream);
cp.async.cg.shared.global [p], [q], 16;
cp.async.wait_group 0;
keys[page * stride + j] = original[j];
"""
        self.assertEqual({line for line, _, _ in native_sites(code)}, {1, 2, 4})
        self.assertEqual({line for line, _, _ in tile_sites('source = """' + code + '"""')},
                         {1, 2, 4})

    def test_does_not_flag_views(self):
        self.assertFalse(tile_sites("v = T.make_tensor_from_addr(ptr, shape, dtype)"))


if __name__ == "__main__":
    unittest.main()
