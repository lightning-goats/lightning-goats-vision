from datetime import UTC,datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

from clip_preflight import capacity,credentials,dates,LIMIT,QUOTA


class PreflightTests(TestCase):
    def test_local_midnight_and_frozen_holdout(self):
        days={"2026-12-20":"holdout","2026-12-21":"train","2026-12-22":"train"}
        instant=datetime(2026,12,21,6,59,45,tzinfo=UTC)
        result=dates(days,{"2026-12-21":"holdout"},instant)
        self.assertEqual(result["next_training"],"2026-12-22")
        self.assertFalse(result["capture_date"])
        days["2026-12-20"]="train"
        self.assertFalse(dates(days,{},instant)["capture_date"])
        self.assertTrue(dates(days,{},instant.replace(hour=7))["capture_date"])

    def test_capacity_preserves_files_and_reserve(self):
        with TemporaryDirectory() as tmp,patch("clip_preflight.shutil.disk_usage") as disk:
            root=Path(tmp)
            folder=root/"recordings"/"sequences"
            folder.mkdir(parents=True)
            file=folder/"existing"
            file.write_bytes(b"sample")
            disk.return_value=SimpleNamespace(free=2*LIMIT)
            self.assertEqual(capacity(root,1)["complete_pairs"],0)
            self.assertEqual(capacity(root,0)["complete_pairs"],1)
            disk.return_value=SimpleNamespace(free=2*QUOTA)
            self.assertEqual(capacity(root,0)["complete_pairs"],(QUOTA-6)//(2*LIMIT))
            self.assertEqual(file.read_bytes(),b"sample")

    def test_private_regular_file_only(self):
        with TemporaryDirectory() as tmp:
            settings=Path(tmp)/"settings"
            settings.write_text('{"host":"192.168.1.2","user":"demo"}')
            password=Path(tmp)/"secret"
            password.write_text("sample")
            password.chmod(0o600)
            self.assertTrue(credentials(settings,password))
            link=Path(tmp)/"link"
            link.symlink_to(password)
            self.assertFalse(credentials(settings,link))
            password.chmod(0o644)
            self.assertFalse(credentials(settings,password))
