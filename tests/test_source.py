import unittest

from energy.source import META, partition


class PartitionTest(unittest.TestCase):
    def test_fixed_order_does_not_depend_on_directory_order(self):
        ids = [f'{i:03d}' for i in range(165)]
        dev, sealed = partition(ids)
        self.assertEqual((len(dev), len(sealed)), (132, 33))
        self.assertEqual(set(dev) | set(sealed), set(ids))
        self.assertEqual(partition(ids[::-1]), (dev, sealed))
        with self.assertRaises(ValueError):
            partition(ids[1:] + [ids[-1]])

    @unittest.skipUnless((META/'split.json').is_file(),'optional fixed directory metadata')
    def test_download_only_allows_ids_bound_to_development_manifest(self):
        from energy.source import access, acquire
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder:
            dev, sealed = access()
            self.assertEqual((len(dev), len(sealed)), (132, 33))
            with self.assertRaises(PermissionError):
                acquire(sealed[0], Path(folder))
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_lfs_requires_matching_object_and_byte_count(self):
        from energy.source import unpack
        ptr = (b'version https://git-lfs.github.com/spec/v1\n'
               b'oid sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n'
               b'size 3\n')
        self.assertEqual(unpack(ptr, lambda: b'abc'), b'abc')
        with self.assertRaises(ValueError):
            unpack(ptr, lambda: b'zzz')
        with self.assertRaises(ValueError):
            unpack(ptr.replace(b'size 3', b'size 4'), lambda: b'abc')
        with self.assertRaises(ValueError):
            unpack(ptr[:18], lambda: b'abc')

    @unittest.skipUnless((META/'split.json').is_file(),'optional fixed directory metadata')
    def test_mismatched_cached_content_cannot_enter_analysis(self):
        from energy.source import access, acquire
        from pathlib import Path
        from tempfile import TemporaryDirectory
        pid = next(iter(access()[0]))
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / f'{pid}.csv').write_bytes(b'damaged')
            with self.assertRaises(ValueError):
                acquire(pid, folder)
