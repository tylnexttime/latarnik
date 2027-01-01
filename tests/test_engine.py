"""The layouts of llama.cpp's settings, without loading llama.cpp."""
import ctypes as C
import unittest

from latarnik.engine import _context_params, _fits


def defaults(new):
    p = _context_params(new)()
    p.n_batch, p.n_ubatch, p.type_k, p.type_v, p.flash_attn = 2048, 512, 1, 1, -1
    p.offload_kqv = p.no_perf = p.op_offload = p.swa_full = True
    return p


def read_as(p, new):
    """What we would see if we took these bytes for the other layout."""
    return _context_params(new).from_buffer_copy(C.string_at(C.addressof(p), C.sizeof(p)).ljust(C.sizeof(_context_params(new)), b"\0"))


class TestLayouts(unittest.TestCase):
    def test_each_layout_is_recognised_and_the_other_is_not(self):
        for new in (True, False):
            self.assertTrue(_fits(defaults(new)))
            self.assertFalse(_fits(read_as(defaults(new), not new)), f"the layout new={new} was taken for the other")

    def test_sizes(self):
        self.assertEqual(C.sizeof(_context_params(False)) - 256, 176)
        self.assertEqual(C.sizeof(_context_params(True)) - 256, 200)


if __name__ == "__main__":
    unittest.main()
