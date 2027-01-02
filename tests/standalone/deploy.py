"""Exercise the installer and both startup hooks without touching system services."""
from contextlib import redirect_stdout, redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

path = Path(__file__).resolve().parents[2]/'tools/standalone/deploy.py'
spec = importlib.util.spec_from_file_location('deployment', path)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
m = d.m
import bridge_abi as abi
CORE = b'custom core'
PROXY = 'system/lib64/libberberis_proxy_libc.so'
GUEST = 'system/lib64/arm64/libandroid.so'


class Deploy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = home = Path(tmp.name)
        self.enterContext(patch.multiple(m, ROOT=home/'teto', CELL=home/'cell.json', STATE=home/'state'))
        self.enterContext(patch.multiple(d, DROPIN=home/'unit/90-teto.conf', BACKUPS=home/'backup',
                                         TOOLS=home/'tools', reload_units=Mock()))
        for rel in ('bin/fsck.erofs', 'lib/x86_64-linux-gnu/libdeflate.so.0'):
            tool = d.TOOLS/rel
            tool.parent.mkdir(parents=True)
            tool.write_bytes(b'test tool')
        self.inspect = self.enterContext(patch.object(m, 'inspect_abi', side_effect=self.inspect_abi))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.binary = m.ROOT/m.BINARY
        self.image = home/'images/system.img'
        self.image.parent.mkdir()
        self.image.write_bytes(b'Android')
        self.other = dict(source='/other', target='/vendor/other')
        self.base = dict(image_dir=str(home), host_uid=1000, android_file_overrides=[self.other])
        self.write(self.base)
        self.session = Mock()
        self.session.stop.side_effect = self.stop
        self.session.start.side_effect = self.start
        self.session.verify.side_effect = lambda installed: self.assertEqual(m.base_cell()[1], installed)

    def stop(self):
        if d.DROPIN.exists():
            m.detach()

    def start(self):
        if d.DROPIN.exists():
            self.assertTrue(m.attach())

    def write(self, data):
        m.CELL.write_bytes(d.encoded(data))

    def inspect_abi(self, cfg, manifest, overrides, inputs):
        return dict(host_abi='x86_64', guest_abi='arm64-v8a', source=dict(commit='commit'),
                    build_source=dict(working_tree=False), files={PROXY: 'abi', m.CORE: 'stock'})

    def deploy(self, core=CORE):
        files = d.plan(core)
        d.apply(self.session, d.differences(files), core is not None)
        self.assertFalse(d.differences(d.plan(core)))

    def overlay(self):
        meta = self.inspect_abi(self.base, None, {}, None)
        meta['files'][GUEST] = 'window'
        mounts = self.base['android_file_overrides']
        src = self.home/'bridge.json'
        src.write_bytes(d.encoded(meta))
        mounts.append(dict(source=str(src), target='/'+m.META))
        self.write(self.base)
        return src

    def test_stock_repeat_update_uninstall(self):
        self.deploy()
        self.deploy()
        self.session.stop.assert_called_once()
        self.session.start.assert_called_once()
        self.assertEqual(len(json.loads(m.CELL.read_bytes())['android_file_overrides']), 3)
        self.assertEqual(d.DROPIN.read_bytes(), (d.HERE/d.DROPIN.name).read_bytes())
        self.deploy(b'new')
        self.assertEqual(self.binary.read_bytes(), b'new')
        self.assertEqual(json.loads((m.STATE/m.METADATA).read_bytes())['files'][m.CORE],d.digest(b'new'))
        self.deploy(None)
        self.deploy(None)
        self.assertEqual(json.loads(m.CELL.read_bytes()), self.base)
        self.assertFalse(m.ROOT.exists())
        self.assertFalse(d.DROPIN.exists())
        self.assertFalse(m.STATE.exists())

    def test_guest_metadata_is_restored(self):
        source = self.overlay()
        old = source.read_bytes()
        self.deploy()
        self.assertTrue(m.attach())
        self.assertEqual(m.base_cell()[0], self.base)
        self.assertEqual(json.loads((m.STATE/m.METADATA).read_bytes())['files'][GUEST], 'window')
        self.deploy(None)
        self.assertEqual(json.loads(m.CELL.read_bytes()), self.base)
        self.assertEqual(source.read_bytes(), old)

    def test_regeneration_supersedes_original_mounts(self):
        source = self.overlay()
        self.deploy()
        self.base['android_file_overrides'] = [self.other]
        source = self.overlay()
        meta = json.loads(source.read_bytes())
        meta['files'][GUEST] = 'updated'
        source.write_bytes(d.encoded(meta))
        self.assertTrue(m.attach())
        self.assertEqual(json.loads((m.STATE/m.METADATA).read_bytes())['files'][GUEST], 'updated')
        self.deploy(None)
        self.assertEqual(json.loads(m.CELL.read_bytes()), self.base)

    def test_only_own_mounts_are_removed(self):
        self.deploy()
        cfg = json.loads(m.CELL.read_bytes())
        cfg['gpu'] = 'amd'
        added = dict(source='/new',target='/system_ext/new')
        cfg['android_file_overrides'].append(added)
        self.write(cfg)
        self.deploy(None)
        self.assertEqual(json.loads(m.CELL.read_bytes()), dict(self.base, gpu='amd',
                         android_file_overrides=[self.other, added]))

    def test_overlay_hashes_do_not_pin_the_host(self):
        source = self.overlay()
        meta = json.loads(source.read_bytes())
        meta['files'][m.CORE] = 'other'
        source.write_bytes(d.encoded(meta))
        self.deploy()
        active = json.loads((m.STATE/m.METADATA).read_bytes())
        self.assertEqual(active['files'][m.CORE], d.digest(CORE))
        self.assertEqual(active['files'][GUEST], 'window')

    def test_foreign_binding(self):
        self.base['android_file_overrides'].append(dict(target='/'+m.CORE, source='/elsewhere'))
        self.write(self.base)
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            self.deploy()
        self.session.stop.assert_not_called()

    def test_read_only_check_and_stopped_session(self):
        files = d.plan(CORE)
        self.assertFalse(m.ROOT.exists())
        self.assertFalse(m.STATE.exists())
        self.assertFalse(d.DROPIN.parent.exists())
        d.apply(Mock(), d.differences(files))
        self.assertEqual(json.loads(m.CELL.read_bytes()), self.base)
        self.start()
        self.assertTrue(m.base_cell()[1])

    def test_image_change_rechecks_abi(self):
        self.deploy()
        self.image.write_bytes(b'different')
        self.inspect.reset_mock()
        self.assertTrue(m.attach())
        self.inspect.assert_called_once()
        self.deploy()
        self.session.stop.assert_called_once()
        self.inspect.side_effect = ValueError('Missing library')
        self.assertFalse(m.attach())
        self.assertEqual(json.loads(m.CELL.read_bytes()), self.base)
        self.deploy(None)

    def test_no_user_bus(self):
        with patch.object(Path, 'is_socket', return_value=False), \
                patch.object(d, 'command', return_value='inactive') as command:
            session = d.Session()
        self.assertFalse(session.units)
        command.assert_called_once_with('/usr/bin/systemctl', 'show', '--value',
                                        '-p', 'ActiveState', 'droidloomd.service', desktop=False)

    def test_unmanaged_state_is_untouched(self):
        self.deploy()
        self.stop()
        for name in (m.METADATA, 'prior.json'):
            with self.subTest(name=name):
                path = m.STATE/name
                path.write_bytes(b'{}')
                with self.assertRaises(ValueError):
                    d.plan(CORE)
                self.assertFalse(m.attach())
                self.assertEqual(path.read_bytes(), b'{}')
                self.assertEqual(json.loads(m.CELL.read_bytes()), self.base)
                path.unlink()

    def test_early_start_and_interrupted_stop(self):
        self.deploy()
        active = m.CELL.read_bytes()
        m.CELL.unlink()
        self.assertFalse(m.attach())
        m.detach()
        m.CELL.write_bytes(active)
        self.assertTrue(m.attach())
        m.CELL.write_bytes(d.encoded(self.base))
        (m.STATE/m.METADATA).unlink()
        self.assertTrue(m.attach())
        self.deploy(None)
        self.assertEqual(json.loads(m.CELL.read_bytes()), self.base)

    def test_modified_metadata_restores_original_cell(self):
        self.deploy()
        meta = m.STATE/m.METADATA
        meta.write_bytes(b'changed')
        self.assertFalse(m.attach())
        self.assertEqual(meta.read_bytes(), b'changed')
        self.assertEqual(json.loads(m.CELL.read_bytes()), self.base)

    def test_foreign_guest_abi(self):
        source = self.overlay()
        self.deploy()
        meta = json.loads(source.read_bytes())
        meta['guest_abi'] = 'arm'
        source.write_bytes(d.encoded(meta))
        self.assertFalse(m.attach())
        self.assertEqual(json.loads(m.CELL.read_bytes()), self.base)
        with self.assertRaisesRegex(ValueError,'guest metadata ABI'):
            d.plan(CORE)

    def test_proxy_override_is_checked(self):
        self.base['android_file_overrides'].append(dict(target='/'+PROXY, source='/actual.so'))
        self.write(self.base)
        self.deploy()
        self.assertEqual(self.inspect.call_args.args[2], {PROXY: '/actual.so'})
        self.inspect.side_effect = ValueError('missing export')
        self.assertFalse(m.attach())
        self.assertEqual(json.loads(m.CELL.read_bytes()), self.base)

    def test_can_add_managed_tools_on_upgrade(self):
        self.deploy()
        manifest = m.ROOT/'manifest.json'
        data = json.loads(manifest.read_bytes())
        for name in ('bridge_abi.py', 'fsck.erofs', 'libdeflate.so.0'):
            (m.ROOT/name).unlink()
            del data['files'][name]
        manifest.write_bytes(d.encoded(data))
        self.deploy()
        self.assertTrue((m.ROOT/'fsck.erofs').is_file())
        self.deploy(None)

    def test_foreign_unit_is_untouched(self):
        d.DROPIN.parent.mkdir()
        d.DROPIN.write_bytes(b'foreign')
        for target in (CORE,None):
            with self.assertRaisesRegex(ValueError,'foreign'):
                d.plan(target)
        self.assertEqual(d.DROPIN.read_bytes(),b'foreign')

    def test_rollback_after_restart(self):
        self.deploy()
        self.session.verify.side_effect = ValueError('bad mount')
        before = {p:d.snapshot(p) for p in d.plan(CORE)}
        with self.assertRaisesRegex(ValueError,'bad mount'):
            self.deploy(b'bad core')
        self.assertEqual(before, {p:d.snapshot(p) for p in before})
        self.assertTrue(m.base_cell()[1])
        self.assertEqual(self.session.start.call_count, 3)

    def test_checksum_mismatch(self):
        (self.home/m.BINARY).write_bytes(CORE)
        (self.home/'SHA256SUMS').write_text(f'{d.digest(CORE)}  {m.BINARY}\n')
        self.assertEqual(d.outputs(self.home), CORE)
        (self.home/m.BINARY).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'checksum'):
            d.outputs(self.home)


class Symbols(unittest.TestCase):
    def setUp(self):
        self.core = SimpleNamespace(bridge=(168, 8), exports={'call': 'FUNC'}, imports={'f@V1': ('libc.so', 'FUNC')})
        self.stock = SimpleNamespace(bridge=(168, 8), exports={'call': 'FUNC'})
        self.provider = SimpleNamespace(exports={'f@V1': 'FUNC'})
        self.proxy = SimpleNamespace(needed={m.BINARY}, imports={'call': (None, 'FUNC')})

    def check(self):
        return abi.check_symbols(self.core, self.stock, {'libc.so': self.provider}, {PROXY: self.proxy})

    def test_compatible(self):
        self.assertEqual(self.check(), 1)

    def test_wrong_callback_version_or_size(self):
        for bridge in ((160, 8), (168, 7), None):
            self.core.bridge = bridge
            with self.assertRaisesRegex(ValueError, 'NativeBridgeItf'):
                self.check()

    def test_wrong_version_provider(self):
        self.core.imports['f@V1'] = ('libm.so', 'FUNC')
        with self.assertRaisesRegex(ValueError, 'libm.so'):
            self.check()

    def test_missing_version(self):
        self.provider.exports = {'f@V2': 'FUNC', 'f': 'FUNC'}
        with self.assertRaisesRegex(ValueError, 'f@V1'):
            self.check()

    def test_missing_or_incompatible_core_export(self):
        for exports in ({}, {'call': 'OBJECT'}):
            self.core.exports = exports
            with self.assertRaisesRegex(ValueError, 'core export'):
                self.check()


if __name__ == '__main__':
    unittest.main()
